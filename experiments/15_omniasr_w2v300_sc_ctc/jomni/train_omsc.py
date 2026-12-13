# Affinage d'Omni 300M (CTCModel) + InterCTC + Self-Conditioned CTC hierarchique (omni_sc.py) depuis un checkpoint Meta (--init-from :
# omniASR-W2V-300M = encodeur auto-supervise, omniASR-CTC-300M-v2 = comme B1). Tete finale neuve (36 symboles).
# Reglages de B1 (train_ctc.py) : AdamW, enc 5e-5, tete 5e-4, gel 500 pas, echauffement 500, decroissance lineaire sur --steps.
# Un pas = --eff-batches lots de --max-sec secondes (2 x 90 s comme B1 sur 2 GPU), en accumulation si un seul GPU.
# Donnees de w2vsc (fiable hors validation, religieux hors JDG, incertaines corrigees, JML transcrit + pseudo-etiquettes).
import os, sys, csv, json, time, random, argparse, contextlib
import torch, torch.nn.functional as F, torch.distributed as dist
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
S='/workspace/zindi'
sys.path.insert(0,S+'/scripts'); sys.path.insert(0,S+'/official')
from omni_sc import OmniSC, syl_bases
from syllabify import tonal_target
from score import measure

ap=argparse.ArgumentParser()
ap.add_argument('--out',required=True); ap.add_argument('--init-from',required=True)
ap.add_argument('--steps',type=int,default=8000)
ap.add_argument('--enc-lr',type=float,default=5e-5); ap.add_argument('--head-lr',type=float,default=5e-4)
ap.add_argument('--freeze-steps',type=int,default=500); ap.add_argument('--warmup',type=int,default=500)
ap.add_argument('--max-sec',type=float,default=90); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-every',type=int,default=1000); ap.add_argument('--eval-limit',type=int,default=0); ap.add_argument('--val-books',default='JDG')
ap.add_argument('--ckpt-layers',action='store_true'); ap.add_argument('--seed',type=int,default=20261206)
ap.add_argument('--workers',type=int,default=6); ap.add_argument('--log-every',type=int,default=100)
ap.add_argument('--eff-batches',type=int,default=2)
ap.add_argument('--extra-labels',default=''); ap.add_argument('--extra-csv',default=''); ap.add_argument('--syl-vocab',required=True)
ap.add_argument('--sc-taps',default='8,16'); ap.add_argument('--sc-weight',type=float,default=0.3); ap.add_argument('--sc-cond',type=int,default=1)
ap.add_argument('--syl-taps',default='4,12,20'); ap.add_argument('--syl-weight',type=float,default=0.15); ap.add_argument('--syl-lr',type=float,default=5e-4)
ap.add_argument('--char-head',default='shared',choices=['shared','dedicated'])
a=ap.parse_args()

dist.init_process_group('nccl'); rank=dist.get_rank(); world=dist.get_world_size()
torch.cuda.set_device(rank); dev=torch.device('cuda',rank)
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
os.makedirs(a.out,exist_ok=True)
def log(*x):
    if rank==0: print(time.strftime('%H:%M:%S'),*x,flush=True)
log('args',vars(a))
PER=a.eff_batches//world; assert PER*world==a.eff_batches,(a.eff_batches,world)

voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
def item(r):
    t=tonal_target(r['transcription'] or '')
    return {'path':S+'/data/'+r['audio_path'],'ids':[sym2id[c] for c in t if c in sym2id],'dur':float(r['duration']),'ref':r['transcription'] or ''}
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
if a.extra_labels:
    LAB={r['id']:r['transcription'] for r in csv.DictReader(open(a.extra_labels,encoding='utf-8'))}
    train+=[item(dict(r,transcription=LAB[r['id']])) for r in rows('Train_uncertain') if r['id'] in LAB]
    log('etiquettes corrigees',len(LAB))
if a.extra_csv:
    EXT=list(csv.DictReader(open(a.extra_csv,encoding='utf-8')))
    for r in EXT:
        it=item(r); it['path']=r['audio_path']; train.append(it)
    log('clips externes',len(EXT))
n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]
SYLV=json.load(open(a.syl_vocab,encoding='utf-8'))['symbols']; SYLI={s:i for i,s in enumerate(SYLV)}
for x in train: x['sids']=[SYLI.get(s,1) for s in syl_bases(x['ref'])]
_ns=sum(len(x['sids']) for x in train)
log('syllabes vocab',len(SYLV),'cibles moyennes %.2f'%(_ns/max(1,len(train))),'inconnues %.4f'%(sum(1 for x in train for s in x['sids'] if s==1)/max(1,_ns)))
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
def wi(_): torch.set_num_threads(1)

torch.manual_seed(a.seed)
TAPS=[int(x) for x in a.sc_taps.split(',') if x]; STAPS=[int(x) for x in a.syl_taps.split(',') if x]
model=OmniSC(len(voc),len(SYLV),taps=TAPS,syl_taps=STAPS,char_head=a.char_head,cond=bool(a.sc_cond),ckpt_layers=a.ckpt_layers)
sd=torch.load(a.init_from,map_location='cpu',weights_only=False)['model']; model.load_meta(sd); del sd
log('init depuis',a.init_from,'sc_taps',model.taps,'syl_taps',model.syl_taps,'tete_caracteres',a.char_head,'syl_n',len(SYLV))
for p in model.frontend_params(): p.requires_grad=False
model=model.to(dev)
ddp=DDP(model,device_ids=[rank]); ddp.register_comm_hook(None,default_hooks.bf16_compress_hook)
head=list(model.head.parameters())+(list(model.sc_cond.parameters()) if model.sc_cond is not None else [])+(list(model.char_head.parameters()) if model.char_head is not None else [])
SYLP=list(model.syl_head.parameters())+list(model.syl_cond.parameters())
hid={id(p) for p in head+SYLP}
enc=[p for p in model.parameters() if p.requires_grad and id(p) not in hid]
log('parametres entraines encodeur %.1fM tete %.3fM syllabes %.3fM'%(sum(p.numel() for p in enc)/1e6,sum(p.numel() for p in head)/1e6,sum(p.numel() for p in SYLP)/1e6))
opt=torch.optim.AdamW([{'params':enc,'lr':0.0},{'params':head,'lr':0.0},{'params':SYLP,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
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
        for W,L,_,_,ix in DataLoader(DS(items),batch_sampler=mine,collate_fn=collate,num_workers=a.workers,worker_init_fn=wi):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                lg,fl=model(W.to(dev,non_blocking=True),L.to(dev))
            for i,h in zip(ix,decode(lg.float(),fl.cpu())): res[i]=h
    torch.cuda.empty_cache()
    allr=[None]*world; dist.all_gather_object(allr,res); model.train()
    merged={}
    for r in allr: merged.update(r)
    m=measure([(items[i]['ref'],merged.get(i,'')) for i in range(len(items))])
    return {k:round(float(m[k]),5) for k in ('score','TSER','TER_conditional') if k in m}
def _ctc(z,T,fl,TL): return F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),T,fl,TL,blank=0,reduction='mean',zero_infinity=True)
def ckpt(step,extra):
    return dict({'model':model.state_dict(),'vocab':voc,'step':step,'args':vars(a),'syl_vocab':SYLV,
        'omni_sc':dict(n_syl=len(SYLV),taps=list(model.taps),syl_taps=list(model.syl_taps),char_head=a.char_head,cond=bool(a.sc_cond))},**extra)

step=0; epoch=0; best=1e9; t0=time.time(); hist=[]; histf=[]; histsy=[]; audio=0.0; skipped=0
ds=DS(train); model.train()
while step<a.steps:
    b=train_batches(train,a.max_sec,a.seed+epoch); nb=len(b)//a.eff_batches*a.eff_batches
    if epoch==0: log('batches par epoque',nb,'soit',nb//a.eff_batches,'pas','lots par pas et par GPU',PER)
    it=iter(DataLoader(ds,batch_sampler=b[rank:nb:world],collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi))
    while step<a.steps:
        grp=[]
        try:
            for _ in range(PER): grp.append(next(it))
        except StopIteration: break
        e,h=sched(step); opt.param_groups[0]['lr']=e; opt.param_groups[1]['lr']=h; opt.param_groups[2]['lr']=h*a.syl_lr/a.head_lr
        opt.zero_grad(set_to_none=True); tl=tf=ts=0.0
        for j,(W,L,T,TL,ix) in enumerate(grp):
            ctx=ddp.no_sync() if j<PER-1 else contextlib.nullcontext()
            with ctx:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    lg,fl=ddp(W.to(dev,non_blocking=True),L.to(dev))
                TT=T.to(dev); TLL=TL.to(dev)
                lf=_ctc(lg,TT,fl,TLL); zs=model.sc_logits
                loss=(1-a.sc_weight)*lf+a.sc_weight*sum(_ctc(z,TT,fl,TLL) for z in zs)/len(zs) if zs else lf
                _S=[train[i]['sids'] for i in ix]; ST=torch.tensor([s for q in _S for s in q],dtype=torch.long,device=dev); SLN=torch.tensor([len(q) for q in _S],dtype=torch.long,device=dev)
                ls=sum(_ctc(z,ST,fl,SLN) for z in model.syl_logits)/len(model.syl_logits)
                loss=loss+a.syl_weight*ls
                (loss/PER).backward()
            tl+=loss.item()/PER; tf+=lf.item()/PER; ts+=ls.item()/PER; audio+=float(L.sum())/16000
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped+=1
        step+=1; hist.append(tl); histf.append(tf); histsy.append(ts)
        if step%a.log_every==0 or step in (1,5,10):
            el=time.time()-t0; k=a.log_every
            log('pas',step,'ep',epoch,'perte %.3f'%(sum(hist[-k:])/len(hist[-k:])),'finale %.3f'%(sum(histf[-k:])/len(histf[-k:])),'syl %.3f'%(sum(histsy[-k:])/len(histsy[-k:])),'gn %.2f'%float(gn),'lr_e %.2e lr_h %.2e'%(e,h),'%.2fs/pas'%(el/step),'audio %.1fh(x%d)'%(audio/3600,world),'mem %.1fGo'%(torch.cuda.max_memory_allocated(dev)/1e9),'saut',skipped)
        if step%a.eval_every==0 or step==a.steps:
            g=evaluate(valg); r=evaluate(valr)
            log('EVAL pas',step,'general',g,'religieux',r)
            crit=g['score']+0.5*r['score']
            if rank==0:
                with open(a.out+'/metrics.jsonl','a') as f: f.write(json.dumps({'step':step,'general':g,'religious':r,'time_s':time.time()-t0})+chr(10))
                if crit<best-1e-4:
                    best=crit; torch.save(ckpt(step,{'general':g,'religious':r}),a.out+'/best.pt'); log('meilleur sauvegarde',best)
            dist.barrier()
    epoch+=1
if rank==0: torch.save(ckpt(step,{}),a.out+'/last.pt'); log('FIN meilleur',best)
dist.destroy_process_group()
