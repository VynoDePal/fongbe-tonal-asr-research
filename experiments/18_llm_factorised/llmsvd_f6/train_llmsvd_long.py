# Copie de train_llmsvd.py : entrainement long avec plateau + arret anticipe (meme logique que train_sv.py) et reprise complete
# (out/state.pt). Encodeur wav2vec2 300M + decodeur 6 couches SVD (init.pt de llmsvd_build.py), trames x2, syllabes tonales
# (syllabeur officiel). Evaluation : glouton avec cache, formule Zindi (score.measure). DDP 2 GPU, AdamW8bit, BF16.
import os,sys,csv,json,time,math,random,argparse
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,torch.distributed as dist
import soundfile as sf
from torch.utils.data import Dataset,DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import bitsandbytes as bnb
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import syllabify
from score import measure
from ctc_model import CTCModel
import llmsvd_model as LM
ap=argparse.ArgumentParser()
ap.add_argument('--init',required=True); ap.add_argument('--out',required=True); ap.add_argument('--steps',type=int,default=20000)
ap.add_argument('--enc-lr',type=float,default=3e-5); ap.add_argument('--dec-lr',type=float,default=1e-4); ap.add_argument('--new-lr',type=float,default=5e-4)
ap.add_argument('--freeze-steps',type=int,default=300); ap.add_argument('--warmup',type=int,default=300)
ap.add_argument('--max-sec',type=float,default=60); ap.add_argument('--max-utt',type=float,default=30)
ap.add_argument('--eval-every',type=int,default=1000); ap.add_argument('--eval-limit',type=int,default=0); ap.add_argument('--val-books',default='JDG')
ap.add_argument('--seed',type=int,default=20261207); ap.add_argument('--workers',type=int,default=5); ap.add_argument('--log-every',type=int,default=100)
ap.add_argument('--extra-labels',default=''); ap.add_argument('--extra-csv',default='')
ap.add_argument('--enc-drop',type=float,default=0.05); ap.add_argument('--mask-prob',type=float,default=0.05); ap.add_argument('--ckpt',type=int,default=1)
ap.add_argument('--plateau',action='store_true'); ap.add_argument('--patience',type=int,default=3)
ap.add_argument('--decay-steps',type=int,default=4000); ap.add_argument('--min-steps',type=int,default=0); ap.add_argument('--resume',action='store_true')
a=ap.parse_args()
dist.init_process_group('nccl'); rank=dist.get_rank(); world=dist.get_world_size()
torch.cuda.set_device(rank); dev=torch.device('cuda',rank)
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
os.makedirs(a.out,exist_ok=True)
def log(*x):
    if rank==0: print(time.strftime('%H:%M:%S'),*x,flush=True)
log('args',vars(a))
CK=torch.load(a.init,map_location='cpu',weights_only=False); VOC=CK['vocab']; C=CK['config']; V={u:i for i,u in enumerate(VOC)}
BOS,EOS,UNK=C['bos'],C['eos'],C['unk']
def toks(t): return [V.get(u,UNK) for u in syllabify(t or '').split()]
def rows(f): return list(csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')))
def item(r,path=None):
    t=r['transcription'] or ''
    return {'path':path or S+'/data/'+r['audio_path'],'dur':float(r['duration']),'ref':t,'ids':toks(t)}
books=set(a.val_books.split(','))
rel=rows('Train_reliable'); bib=rows('Train_religious')
train=[item(r) for r in rel if r['recommended_validation']!='1']+[item(r) for r in bib if r['book'] not in books]
valg=[item(r) for r in rel if r['recommended_validation']=='1']; valr=[item(r) for r in bib if r['book'] in books]
if a.extra_labels:
    LAB={r['id']:r['transcription'] for r in csv.DictReader(open(a.extra_labels,encoding='utf-8'))}
    train+=[item(dict(r,transcription=LAB[r['id']])) for r in rows('Train_uncertain') if r['id'] in LAB]; log('etiquettes corrigees',len(LAB))
if a.extra_csv:
    EXT=list(csv.DictReader(open(a.extra_csv,encoding='utf-8')))
    for r in EXT: train.append(item(r,r['audio_path']))
    log('clips externes',len(EXT))
n0=len(train); train=[x for x in train if 0.5<=x['dur']<=a.max_utt and x['ids']]
nt=sum(len(x['ids']) for x in train)
log('train',len(train),'/',n0,'heures %.1f'%(sum(x['dur'] for x in train)/3600),'syllabes/s %.2f'%(nt/sum(x['dur'] for x in train)),'valg',len(valg),'valr',len(valr),'vocab',len(VOC))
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
def read(p):
    w,sr=sf.read(p,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    assert sr==16000, sr
    x=torch.from_numpy(np.ascontiguousarray(w)); return F.layer_norm(x,x.shape)
class DS(Dataset):
    def __init__(s,items): s.items=items
    def __len__(s): return len(s.items)
    def __getitem__(s,i): it=s.items[i]; return read(it['path']),it['ids'],i
def collate(b):
    L=torch.tensor([x[0].shape[0] for x in b]); W=torch.zeros(len(b),int(L.max()))
    for j,x in enumerate(b): W[j,:x[0].shape[0]]=x[0]
    return W,L,[x[1] for x in b],[x[2] for x in b]
def wi(_): torch.set_num_threads(1)
torch.manual_seed(a.seed)
enc=CTCModel(2,drop=a.enc_drop,mask_prob=a.mask_prob,ckpt_layers=bool(a.ckpt)); mk=enc.load_state_dict(CK['enc'],strict=False)
assert not mk.unexpected_keys and set(mk.missing_keys)<={'head.weight','head.bias'}, mk
enc.head=nn.Identity()
dec=LM.LLMDec(len(C['keep']),C['rdd'],C['rdf'],C['nemb'],C['nout'],C['stack'],ff=C['ff']); dec.load_state_dict(CK['dec'],strict=True); dec.ckpt=bool(a.ckpt)
del CK
class Net(nn.Module):
    def __init__(s,e,d): super().__init__(); s.enc=e; s.dec=d
    def forward(s,W,L,T):
        h,fl=s.enc(W,L); return s.dec.tf(h,fl.tolist(),T,BOS,EOS)
net=Net(enc,dec).to(dev)
ddp=DDP(net,device_ids=[rank],gradient_as_bucket_view=True)
NEW=list(dec.proj.parameters())+[dec.prefix]+list(dec.emb.parameters())+list(dec.out.parameters()); nid={id(p) for p in NEW}
DECP=[p for p in dec.parameters() if id(p) not in nid]; ENCP=list(enc.parameters())
assert len(NEW)+len(DECP)+len(ENCP)==len(list(net.parameters()))
log('parametres encodeur %.1fM decodeur %.1fM nouveaux %.1fM'%(sum(p.numel() for p in ENCP)/1e6,sum(p.numel() for p in DECP)/1e6,sum(p.numel() for p in NEW)/1e6),'config',{k:C[k] for k in ('keep','rho','stack','rdd','rdf')})
opt=bnb.optim.AdamW8bit([{'params':ENCP,'lr':0.0},{'params':DECP,'lr':0.0},{'params':NEW,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
DECAY=[None]
def sched(step):
    if a.plateau:
        if DECAY[0] is None and step>=a.steps-a.decay_steps: DECAY[0]=a.steps-a.decay_steps
        dec_=1.0 if DECAY[0] is None else max(0.05,1-(step-DECAY[0])/a.decay_steps)
    else:
        dec_=max(0.05,1-step/a.steps)
    w=min(1.0,(step+1)/a.warmup)
    e=0.0 if step<a.freeze_steps else a.enc_lr*min(1.0,(step-a.freeze_steps+1)/a.warmup)*dec_
    return e,a.dec_lr*w*dec_,a.new_lr*w*dec_
@torch.no_grad()
def evaluate(items):
    net.eval(); torch.cuda.empty_cache(); res={}; st=[0.0,0,0]
    for i in range(rank,len(items),world):
        it=items[i]; w=read(it['path']).to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h,fl=net.enc(w[None],torch.tensor([w.shape[0]],device=dev)); n=int(fl[0])
            if it['ids']:
                lg,tg=net.dec.tf(h,[n],[it['ids']],BOS,EOS); st[0]+=float(F.cross_entropy(lg.float(),tg,reduction='sum')); st[1]+=tg.numel(); st[2]+=int((lg.argmax(-1)==tg).sum())
            o=net.dec.greedy(h,n,BOS,EOS,int(it['dur']*8)+10,ban=(0,1))
        res[i]=' '.join(LM.unit_text(VOC[t]) for t in o if t>UNK)
    allr=[None]*world; dist.all_gather_object(allr,(res,st)); net.train(); torch.cuda.empty_cache()
    merged={}; S3=[0.0,0,0]
    for r_,s_ in allr:
        merged.update(r_)
        for k in range(3): S3[k]+=s_[k]
    pairs=[(items[i]['ref'],merged.get(i,'')) for i in range(len(items))]
    m=measure(pairs); out={k:round(float(m[k]),5) for k in ('score','TSER','TER_conditional') if k in m}
    hl=sum(len(h) for _,h in pairs); rl=sum(len(' '.join(r.split())) for r,_ in pairs)
    al=dict(perte_tf=round(S3[0]/max(1,S3[1]),4),precision_tf=round(S3[2]/max(1,S3[1]),4),ratio_longueur=round(hl/max(1,rl),4),vides=sum(1 for _,h in pairs if not h))
    return out,al,pairs
step=0; ep=0; eb=0; best=1e9; bad=0; STOP=False; skipped=0; t0=time.time(); hist=[]; hacc=[]
SP=a.out+'/state.pt'
if a.resume and os.path.exists(SP):
    st=torch.load(SP,map_location='cpu',weights_only=False)
    net.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
    step=st['step']; ep=st['epoch']; eb=st['eb']; best=st['best']; bad=st['bad']; STOP=st['stop']; skipped=st['skipped']; DECAY[0]=st['decay']; t0=time.time()-st['elapsed']
    del st; torch.manual_seed(a.seed+1000003*rank+step)
    log('reprise pas',step,'epoque',ep,'lot',eb,'meilleur',best,'sans_gain',bad,'decroissance',DECAY[0],'arret',STOP)
dist.barrier()
def save_state():
    if rank==0:
        torch.save({'model':net.state_dict(),'opt':opt.state_dict(),'step':step,'epoch':ep,'eb':eb,'best':best,'bad':bad,'stop':STOP,'skipped':skipped,'decay':DECAY[0],'elapsed':time.time()-t0,'args':vars(a)},SP+'.tmp'); os.replace(SP+'.tmp',SP)
    dist.barrier()
ds=DS(train); net.train()
while step<a.steps and not STOP:
    b=train_batches(train,a.max_sec,a.seed+ep); nb=len(b)//world*world
    if ep==0 and eb==0: log('batches par epoque',nb,'soit',nb//world,'pas')
    loader=DataLoader(ds,batch_sampler=b[rank:nb:world][eb:],collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for W,L,T,ix in loader:
        if step>=a.steps or STOP: break
        e,d,nw=sched(step); opt.param_groups[0]['lr']=e; opt.param_groups[1]['lr']=d; opt.param_groups[2]['lr']=nw
        W=W.to(dev,non_blocking=True); L=L.to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg,tg=ddp(W,L,T)
        loss=F.cross_entropy(lg.float(),tg)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped+=1
        step+=1; eb+=1; hist.append(loss.item()); hacc.append(float((lg.argmax(-1)==tg).float().mean()))
        if step%a.log_every==0 or step in (1,5,10):
            k=min(len(hist),a.log_every); el=time.time()-t0
            log('pas',step,'ep',ep,'perte %.3f'%(sum(hist[-k:])/k),'precision %.3f'%(sum(hacc[-k:])/k),'gn %.2f'%float(gn),'lr_e %.2e lr_d %.2e lr_n %.2e'%(e,d,nw),'%.2fs/pas'%(el/step),'mem %.1fGo'%(torch.cuda.max_memory_allocated(dev)/1e9),'saut',skipped)
        if step%a.eval_every==0 or step==a.steps:
            g,ga,gp=evaluate(valg); r,ra,_=evaluate(valr)
            log('EVAL pas',step,'general',g,'religieux',r); log('ALIGN pas',step,'general',ga,'religieux',ra)
            for ref_,hyp in [p for p in gp if len(p[0])>40][:2]: log('EXEMPLE ref',ref_[:160],'|| hyp',hyp[:160])
            crit=g['score']+0.5*r['score']; improved=crit<best-1e-4
            if improved: best=crit; bad=0
            else: bad+=1
            if a.plateau and DECAY[0] is None and bad>=a.patience and step>=a.min_steps: DECAY[0]=step; log('stagnation',bad,'evaluations : decroissance du taux sur',a.decay_steps,'pas a partir du pas',step)
            if a.plateau and DECAY[0] is not None and step>=DECAY[0]+a.decay_steps: STOP=True; log('arret anticipe au pas',step)
            if rank==0:
                with open(a.out+'/metrics.jsonl','a') as f: f.write(json.dumps({'step':step,'general':g,'religious':r,'align_general':ga,'align_religious':ra,'time_s':time.time()-t0})+chr(10))
                if improved:
                    torch.save({'enc':net.enc.state_dict(),'dec':net.dec.state_dict(),'vocab':VOC,'config':C,'step':step,'general':g,'religious':r},a.out+'/best.pt.tmp'); os.replace(a.out+'/best.pt.tmp',a.out+'/best.pt'); log('meilleur sauvegarde',best)
            dist.barrier(); save_state()
    ep+=1; eb=0
log('FIN meilleur',best)
dist.destroy_process_group()
