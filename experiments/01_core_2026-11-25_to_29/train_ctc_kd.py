import os, sys, csv, json, math, time, random, argparse
import torch, torch.nn.functional as F, torch.distributed as dist
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
S='/workspace/zindi'
sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from ctc_model import CTCModel
import numpy as np
from syllabify import tonal_target
from score import measure

ap=argparse.ArgumentParser()
ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=6000)
ap.add_argument('--enc-lr',type=float,default=5e-5)
ap.add_argument('--head-lr',type=float,default=5e-4)
ap.add_argument('--freeze-steps',type=int,default=500)
ap.add_argument('--warmup',type=int,default=500)
ap.add_argument('--max-sec',type=float,default=120)
ap.add_argument('--max-utt',type=float,default=30)
ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-every',type=int,default=1000)
ap.add_argument('--eval-limit',type=int,default=0)
ap.add_argument('--val-books',default='JDG')
ap.add_argument('--ckpt-layers',action='store_true')
ap.add_argument('--seed',type=int,default=20261125)
ap.add_argument('--workers',type=int,default=6)
ap.add_argument('--log-every',type=int,default=50)
ap.add_argument('--extra-ids',default='')
ap.add_argument('--init',default='')
ap.add_argument('--teacher',required=True)
ap.add_argument('--kd-weight',type=float,default=1.0)
a=ap.parse_args()

dist.init_process_group('nccl'); rank=dist.get_rank(); world=dist.get_world_size()
torch.cuda.set_device(rank); dev=torch.device('cuda',rank)
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
os.makedirs(a.out,exist_ok=True)
def log(*x):
    if rank==0: print(time.strftime('%H:%M:%S'),*x,flush=True)
log('args',vars(a))

voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
def item(r):
    t=tonal_target(r['transcription'] or '')
    return {'path':S+'/data/'+r['audio_path'],'ids':[sym2id[c] for c in t if c in sym2id],'dur':float(r['duration']),'ref':r['transcription'] or '','id':r['id']}
def nframes(n):
    for k,s in [(10,5)]+[(3,2)]*4+[(2,2)]*2: n=(n-k)//s+1
    return n
def feasible(it):
    ids=it['ids']; rep=sum(1 for i in range(1,len(ids)) if ids[i]==ids[i-1])
    return len(ids)>0 and nframes(int(it['dur']*16000))>=len(ids)+rep
books=set(a.val_books.split(','))
rel=rows('Train_reliable'); bib=rows('Train_religious')
train=[item(r) for r in rel if r['recommended_validation']!='1']+[item(r) for r in bib if r['book'] not in books]
valg=[item(r) for r in rel if r['recommended_validation']=='1']
valr=[item(r) for r in bib if r['book'] in books]
if a.extra_ids:
    keep=set(open(a.extra_ids).read().split())
    train+=[item(r) for r in rows('Train_uncertain') if r['id'] in keep]
n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]
log('train',len(train),'/',n0,'heures %.1f'%(sum(x['dur'] for x in train)/3600),'valg',len(valg),'valr',len(valr))
if a.eval_limit:
    rg=random.Random(0); valg=rg.sample(valg,min(a.eval_limit,len(valg))); valr=rg.sample(valr,min(a.eval_limit,len(valr)))

def batches_of(order,items,max_sec):
    out=[];cur=[];mx=0.0
    for i in order:
        d=items[i]['dur']
        if cur and max(mx,d)*(len(cur)+1)>max_sec: out.append(cur);cur=[];mx=0.0
        cur.append(i);mx=max(mx,d)
    if cur: out.append(cur)
    return out
def train_batches(items,max_sec,seed):
    rng=random.Random(seed); idx=list(range(len(items))); rng.shuffle(idx); out=[]
    for c in range(0,len(idx),4000):
        out+=batches_of(sorted(idx[c:c+4000],key=lambda i:items[i]['dur']),items,max_sec)
    rng.shuffle(out); return out

class DS(Dataset):
    def __init__(s,items): s.items=items
    def __len__(s): return len(s.items)
    def __getitem__(s,i):
        it=s.items[i]; w,sr=sf.read(it['path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        w=torch.from_numpy(w); w=(w-w.mean())/(w.std()+1e-7)
        return w,torch.tensor(it['ids'],dtype=torch.long),i
def collate(b):
    L=torch.tensor([len(x[0]) for x in b]); W=torch.zeros(len(b),int(L.max()))
    for j,x in enumerate(b): W[j,:len(x[0])]=x[0]
    return W,L,torch.cat([x[1] for x in b]),torch.tensor([len(x[1]) for x in b]),[x[2] for x in b]

class DSKD(DS):
    def __init__(s,items,prefixes):
        super().__init__(items); s.pref=prefixes; s.mm=None; s.idx={}
        for k,p in enumerate(prefixes):
            J=json.load(open(p+".json")); s.C=J["nclass"]
            for i,(o,n) in J["index"].items(): s.idx[i]=(k,o,n)
    def __getitem__(s,i):
        w,ids,ii=DS.__getitem__(s,i)
        if s.mm is None: s.mm=[np.memmap(p+".bin",dtype=np.float16,mode="r") for p in s.pref]
        t=s.idx.get(s.items[i]["id"])
        if t is None: tp=torch.zeros(0,s.C)
        else:
            k,o,n=t; tp=torch.from_numpy(np.array(s.mm[k][o*s.C:(o+n)*s.C],dtype=np.float32).reshape(n,s.C))
        return w,ids,ii,tp
def collate_kd(b):
    W,L,T,TL,ix=collate([x[:3] for x in b])
    N=torch.tensor([x[3].shape[0] for x in b]); TP=torch.zeros(len(b),max(1,int(N.max())),b[0][3].shape[1])
    for j,x in enumerate(b): TP[j,:x[3].shape[0]]=x[3]
    return W,L,T,TL,ix,TP,N
torch.manual_seed(a.seed)
model=CTCModel(len(voc),ckpt_layers=a.ckpt_layers)
sd=torch.load(S+'/model/omniASR-CTC-300M-v2.pt',map_location='cpu',weights_only=False)['model']
model.load_meta(sd); del sd
if a.init:
    model.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=False)['model']); log('init depuis',a.init)
for p in model.frontend_params(): p.requires_grad=False
model=model.to(dev)
ddp=DDP(model,device_ids=[rank]); ddp.register_comm_hook(None,default_hooks.bf16_compress_hook)
head=list(model.head.parameters()); hid={id(p) for p in head}
enc=[p for p in model.parameters() if p.requires_grad and id(p) not in hid]
log('parametres entraines encodeur %.1fM tete %.3fM'%(sum(p.numel() for p in enc)/1e6,sum(p.numel() for p in head)/1e6))
opt=torch.optim.AdamW([{'params':enc,'lr':0.0},{'params':head,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
def sched(step):
    dec=max(0.05,1-step/a.steps)
    h=a.head_lr*min(1.0,(step+1)/a.warmup)*dec
    e=0.0 if step<a.freeze_steps else a.enc_lr*min(1.0,(step-a.freeze_steps+1)/a.warmup)*dec
    return e,h

def decode(lg,fl):
    am=lg.argmax(-1).cpu(); out=[]
    for b in range(am.shape[0]):
        s=[];prev=-1
        for i in am[b,:int(fl[b])].tolist():
            if i!=prev and i!=0: s.append(voc[i])
            prev=i
        out.append(' '.join(''.join(s).split()))
    return out
@torch.no_grad()
def evaluate(items):
    model.eval(); torch.cuda.empty_cache()
    order=sorted(range(len(items)),key=lambda i:items[i]['dur'])
    mine=batches_of(order,items,a.eval_sec)[rank::world]; res={}
    if mine:
        for W,L,_,_,ix in DataLoader(DS(items),batch_sampler=mine,collate_fn=collate,num_workers=a.workers):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                lg,fl=model(W.to(dev,non_blocking=True),L.to(dev))
            for i,h in zip(ix,decode(lg.float(),fl.cpu())): res[i]=h
    torch.cuda.empty_cache()
    allr=[None]*world; dist.all_gather_object(allr,res); model.train()
    merged={}
    for r in allr: merged.update(r)
    m=measure([(items[i]['ref'],merged.get(i,'')) for i in range(len(items))])
    return {k:round(float(m[k]),5) for k in ('score','TSER','TER_conditional') if k in m}

step=0; epoch=0; best=1e9; t0=time.time(); hist=[]; CTCH=[]; KLH=[]; audio=0.0; skipped=0
ds=DSKD(train,a.teacher.split(',')); model.train()
log('professeur : clips couverts',sum(1 for x in train if x['id'] in ds.idx),'/',len(train))
while step<a.steps:
    b=train_batches(train,a.max_sec,a.seed+epoch); nb=len(b)//world*world
    if epoch==0: log('batches par epoque',nb,'soit',nb//world,'pas')
    loader=DataLoader(ds,batch_sampler=b[rank:nb:world],collate_fn=collate_kd,num_workers=a.workers,pin_memory=True,prefetch_factor=4)
    for W,L,T,TL,ix,TP,TN in loader:
        if step>=a.steps: break
        e,h=sched(step); opt.param_groups[0]['lr']=e; opt.param_groups[1]['lr']=h
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg,fl=ddp(W.to(dev,non_blocking=True),L.to(dev))
        lps=F.log_softmax(lg.float(),-1); lp=lps.transpose(0,1)
        ctc=F.ctc_loss(lp,T.to(dev),fl,TL.to(dev),blank=0,reduction='mean',zero_infinity=True)
        Tm=min(lps.shape[1],TP.shape[1]); tp=TP[:,:Tm].to(dev,non_blocking=True)
        fr=torch.arange(Tm,device=dev)[None]<torch.minimum(fl.to(dev),TN.to(dev))[:,None]
        kl=((tp.exp()*(tp-lps[:,:Tm])).sum(-1)*fr).sum()/fr.sum().clamp(min=1)
        loss=ctc+a.kd_weight*kl; CTCH.append(ctc.item()); KLH.append(kl.item())
        opt.zero_grad(set_to_none=True); loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped+=1
        step+=1; audio+=float(L.sum())/16000; hist.append(loss.item())
        if step%a.log_every==0 or step in (1,5,10):
            el=time.time()-t0
            log('pas',step,'ep',epoch,'perte %.3f'%(sum(hist[-a.log_every:])/len(hist[-a.log_every:])),'ctc %.3f kl %.3f'%(sum(CTCH[-a.log_every:])/len(CTCH[-a.log_every:]),sum(KLH[-a.log_every:])/len(KLH[-a.log_every:])),'gn %.2f'%float(gn),'lr_e %.2e lr_h %.2e'%(e,h),'%.2fs/pas'%(el/step),'audio %.1fh(x%d)'%(audio/3600,world),'mem %.1fGo'%(torch.cuda.max_memory_allocated(dev)/1e9),'saut',skipped)
        if step%a.eval_every==0 or step==a.steps:
            g=evaluate(valg); r=evaluate(valr)
            log('EVAL pas',step,'general',g,'religieux',r)
            if rank==0:
                with open(a.out+'/metrics.jsonl','a') as f: f.write(json.dumps({'step':step,'general':g,'religious':r,'time_s':time.time()-t0})+'\n')
                if g['score']<best:
                    best=g['score']; torch.save({'model':model.state_dict(),'vocab':voc,'step':step,'general':g,'religious':r,'args':vars(a)},a.out+'/best.pt'); log('meilleur sauvegarde',best)
            dist.barrier()
    epoch+=1
if rank==0: torch.save({'model':model.state_dict(),'vocab':voc,'step':step,'args':vars(a)},a.out+'/last.pt'); log('FIN meilleur',best)
dist.destroy_process_group()

