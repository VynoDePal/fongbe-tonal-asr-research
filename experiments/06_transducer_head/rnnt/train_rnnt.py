# Essai hybride CTC + transducteur (RNN-T) sur l'encodeur avg70 (runs/w2vavg70/best.pt, lu sans modification), degel des N dernieres couches.
#   A : poursuite CTC seule (controle) : memes couches degelees, memes lots, memes masques.
#   B : CTC + tete transducteur neuve (rnnt_lib), perte ctc_w*CTC + rnnt_w*RNNT (RNN-T normalisee par la longueur de la cible).
#       Pendant les premiers pas, la perte RNN-T n'envoie pas de gradient dans l'encodeur (seule la tete apprend).
# Evaluation en cours d'entrainement : clips de reglage (diag_wnb/nb_1000.pkl) uniquement.
# Fin : log-probabilites CTC des 3590 clips de validation ; pour B, transcription gloutonne du transducteur et score RNN-T des N-best avg70.
import os, sys, csv, json, time, random, argparse, math, pickle
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
import gc as _gc
from torch.utils.data import Dataset, DataLoader
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import tonal_target
from score import measure
from rnnt_lib import TransducerHead, rnnt_losses, greedy, score_hyps
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
ap=argparse.ArgumentParser()
ap.add_argument('--mode',choices=['A','B'],required=True); ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=2000); ap.add_argument('--unfreeze',type=int,default=4)
ap.add_argument('--enc-lr',type=float,default=5e-6); ap.add_argument('--head-lr',type=float,default=1e-5); ap.add_argument('--rnnt-lr',type=float,default=1e-3)
ap.add_argument('--warmup',type=int,default=100); ap.add_argument('--decay-from',type=int,default=1000)
ap.add_argument('--ctc-w',type=float,default=0.7); ap.add_argument('--rnnt-w',type=float,default=0.3); ap.add_argument('--rnnt-detach-steps',type=int,default=300)
ap.add_argument('--d',type=int,default=320); ap.add_argument('--sub',type=int,default=2); ap.add_argument('--rnnt-drop',type=float,default=0.1)
ap.add_argument('--max-sec',type=float,default=90); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-steps',default='0,500,1000,1500,2000'); ap.add_argument('--ckpt-steps',default='2000')
ap.add_argument('--log-every',type=int,default=50); ap.add_argument('--gstat-every',type=int,default=100)
ap.add_argument('--seed',type=int,default=20261201); ap.add_argument('--workers',type=int,default=6); ap.add_argument('--enc-mask',type=float,default=0.05)
ap.add_argument('--init',default=S+'/runs/w2vavg70/best.pt'); ap.add_argument('--nb',default=S+'/diag_wnb/nb_all_avg70.pkl'); ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl')
ap.add_argument('--eval-limit',type=int,default=0); ap.add_argument('--dump-limit',type=int,default=0); ap.add_argument('--first-long',action='store_true')
ap.add_argument('--micro',type=int,default=1)
a=ap.parse_args()
dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out,exist_ok=True)
EVS={int(x) for x in a.eval_steps.split(',') if x}
CKS=set() if a.ckpt_steps in ('','none') else {int(x) for x in a.ckpt_steps.split(',') if x}
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
def jl(d):
    with open(a.out+'/metrics.jsonl','a') as fo: fo.write(json.dumps(d)+chr(10))
log('args',vars(a))
ck=torch.load(a.init,map_location='cpu',weights_only=False); voc=ck['vocab']
assert voc==json.load(open(S+'/scripts/vocab_b1.json'))['symbols'], 'vocabulaire different de vocab_b1'
sym2id={s:i for i,s in enumerate(voc)}
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious')
def item(r,g=''):
    t=tonal_target(r['transcription'] or '')
    return dict(id=r['id'],g=g,path=S+'/data/'+r['audio_path'],ids=[sym2id[c] for c in t if c in sym2id],dur=float(r['duration']),ref=r['transcription'] or '')
def nframes(n): return (1+(n-400)//160)//2 if n>=400 else 0
def feasible(it):
    ids=it['ids']; rep=sum(1 for i in range(1,len(ids)) if ids[i]==ids[i-1])
    return len(ids)>0 and nframes(int(it['dur']*16000))>=len(ids)+rep
train=[item(r) for r in rel if r['recommended_validation']!='1']+[item(r) for r in bib if r['book']!='JDG']
n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]
val=[item(r,'general') for r in rel if r['recommended_validation']=='1']+[item(r,'religieux') for r in bib if r['book']=='JDG']
TID={x['id'] for x in pickle.load(open(a.tune_from,'rb'))['items']}
tune=[x for x in val if x['id'] in TID]
if a.eval_limit: tune=random.Random(0).sample(tune,min(a.eval_limit,len(tune)))
dumpset=val
if a.dump_limit:
    q=max(1,a.dump_limit//4); dumpset=[]
    for tt in (True,False):
        for gname in ('general','religieux'): dumpset+=[x for x in val if (x['id'] in TID)==tt and x['g']==gname][:q]
log('train',len(train),'/',n0,'heures %.1f'%(sum(x['dur'] for x in train)/3600),'validation',len(val),'reglage',len(tune),'dump',len(dumpset))
def batches_of(order,items,max_sec):
    out=[];cur=[];mx=0.0
    for i in order:
        d=items[i]['dur']
        if cur and max(mx,d)*(len(cur)+1)>max_sec: out.append(cur);cur=[];mx=0.0
        cur.append(i);mx=max(mx,d)
    if cur: out.append(cur)
    return out
def train_batches(items,max_sec,seed,first_long=False):
    rng=random.Random(seed); idx=list(range(len(items))); rng.shuffle(idx); out=[]
    for c in range(0,len(idx),4000): out+=batches_of(sorted(idx[c:c+4000],key=lambda i:items[i]['dur']),items,max_sec)
    rng.shuffle(out)
    if first_long:
        k=max(range(len(out)),key=lambda j:len(out[j])*max(items[i]['dur'] for i in out[j])*max(len(items[i]['ids']) for i in out[j]))
        out.insert(0,out.pop(k))
    return out
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
def feats(path):
    w,sr=sf.read(path,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    assert sr==16000, sr
    x=FE(w,sampling_rate=16000,padding=False,pad_to_multiple_of=None,return_tensors='np',return_attention_mask=False)['input_features'][0]
    return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
class DS(Dataset):
    def __init__(s,items): s.items=items
    def __len__(s): return len(s.items)
    def __getitem__(s,i): it=s.items[i]; return feats(it['path']),it['ids'],i
def collate(b):
    L=torch.tensor([x[0].shape[0] for x in b]); T=int(L.max())
    X=torch.zeros(len(b),T,b[0][0].shape[1]); M=torch.zeros(len(b),T,dtype=torch.long)
    for j,x in enumerate(b): X[j,:x[0].shape[0]]=x[0]; M[j,:x[0].shape[0]]=1
    seqs=[x[1] for x in b]
    return X,M,torch.cat([torch.tensor(s,dtype=torch.long) for s in seqs]),torch.tensor([len(s) for s in seqs]),seqs,[x[2] for x in b]
def wi(_): torch.set_num_threads(1)
def time_mask(M):
    if a.enc_mask<=0: return None
    B,T=M.shape; mk=torch.zeros(B,T,dtype=torch.bool)
    for j in range(B):
        n=int(M[j].sum()); k=max(1,int(round(a.enc_mask*n/10)))
        for _ in range(k): s0=random.randint(0,max(0,n-10)); mk[j,s0:min(n,s0+10)]=True
    return mk
cfg=Wav2Vec2BertConfig.from_dict(ck['config']); model=Wav2Vec2BertForCTC(cfg); model.load_state_dict(ck['model'])
log('init',a.init,'pas',ck.get('step'),'moyenne',ck.get('avg')); del ck
model.to(dev)
for p in model.parameters(): p.requires_grad_(False)
LAYERS=model.wav2vec2_bert.encoder.layers; NL=len(LAYERS); TL=list(range(NL-a.unfreeze,NL)); TLS=set(TL)
for i in TL:
    for p in LAYERS[i].parameters(): p.requires_grad_(True)
for p in model.lm_head.parameters(): p.requires_grad_(True)
EP=[p for i in TL for p in LAYERS[i].parameters()]; HP=list(model.lm_head.parameters())
head=None; RP=[]
if a.mode=='B':
    head=TransducerHead(V=len(voc),enc_dim=model.lm_head.in_features,d=a.d,pred=a.d,sub=a.sub,drop=a.rnnt_drop).to(dev); RP=list(head.parameters())
log('couches degelees',TL,'encodeur %.1fM tete CTC %d transducteur %.3fM'%(sum(p.numel() for p in EP)/1e6,sum(p.numel() for p in HP),sum(p.numel() for p in RP)/1e6))
groups=[{'params':EP,'lr':0.0,'base':a.enc_lr},{'params':HP,'lr':0.0,'base':a.head_lr}]+([{'params':RP,'lr':0.0,'base':a.rnnt_lr}] if RP else [])
opt=torch.optim.AdamW(groups,betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
def lrf(step):
    f=min(1.0,(step+1)/a.warmup)
    if a.decay_from and step>=a.decay_from: f*=max(0.05,1-(step-a.decay_from)/max(1,a.steps-a.decay_from))
    return f
def set_train_modes():
    model.eval()
    for i in TL: LAYERS[i].train()
    model.dropout.train()
    if head is not None: head.train()
def fwd(X,M,mi,grad):
    ctx=torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast('cuda',dtype=torch.bfloat16):
        kw=dict(input_features=X.to(dev,non_blocking=True),attention_mask=M.to(dev))
        if mi is not None: kw['mask_time_indices']=mi.to(dev)
        H=model.wav2vec2_bert(**kw).last_hidden_state
        lg=model.lm_head(model.dropout(H))
    return H.float(),lg.float()
def ctc_text(am):
    s=[];prev=-1
    for t in am.tolist():
        if t!=prev and t!=0: s.append(voc[t])
        prev=t
    return ' '.join(''.join(s).split())
def ids2text(ids): return ' '.join(''.join(voc[k] for k in ids).split())
@torch.no_grad()
def evaluate(step):
    model.eval()
    if head is not None: head.eval()
    order=sorted(range(len(tune)),key=lambda i:tune[i]['dur']); bat=batches_of(order,tune,a.eval_sec)
    hyp={}; hr={}; do_r=head is not None and step>0
    for X,M,T,TLn,seqs,ix in DataLoader(DS(tune),batch_sampler=bat,collate_fn=collate,num_workers=min(a.workers,4),worker_init_fn=wi):
        H,lg=fwd(X,M,None,False); am=lg.argmax(-1).cpu(); fl=M.sum(1)
        for b,i in enumerate(ix): hyp[i]=ctc_text(am[b,:int(fl[b])])
        if do_r:
            f,fl2=head.enc_proj(H,M.to(dev).sum(1))
            for b,i in enumerate(ix): hr[i]=ids2text(greedy(head,f[b,:int(fl2[b])]))
    o={}
    for name,hh in (('ctc',hyp),('rnnt',hr)):
        if not hh: continue
        for gname in ('general','religieux'):
            idx=[i for i in range(len(tune)) if tune[i]['g']==gname]
            if idx: m=measure([(tune[i]['ref'],hh[i]) for i in idx]); o[name+'_'+gname]=round(float(m['score']),5)
        o[name+'_composite']=round(o.get(name+'_general',0)+0.5*o.get(name+'_religieux',0),5)
    set_train_modes(); return o
def save(step):
    torch.save(dict(model=model.state_dict(),config=model.config.to_dict(),vocab=voc,kind='w2v-bert-2.0',step=step,mode=a.mode,
        head=head.state_dict() if head is not None else None,head_cfg=head.cfg() if head is not None else None,args=vars(a)),a.out+'/ckpt_%d.pt'%step)
    log('checkpoint',step)
set_train_modes()
if 0 in EVS:
    ev=evaluate(0); log('EVAL pas 0',json.dumps(ev)); jl(dict(type='eval',step=0,**ev))
ds=DS(train); step=0; epoch=0; t0=time.time(); win=[]; skipped=0; gs_ok=True; oom=0
def split(X,M,seqs,m):
    n=len(seqs); m=max(1,min(m,n)); sz=math.ceil(n/m); out=[]
    for i0 in range(0,n,sz):
        i1=min(n,i0+sz); Mk=M[i0:i1]; L=int(Mk.sum(1).max()); sk=seqs[i0:i1]
        out.append((X[i0:i1,:L],Mk[:,:L],torch.cat([torch.tensor(s,dtype=torch.long) for s in sk]),torch.tensor([len(s) for s in sk]),sk))
    return out
def one(X,M,T,TLn,seqs,step,w=1.0,first=True):
    global gs_ok
    mi=time_mask(M)
    H,lg=fwd(X,M,mi,True)
    Md=M.to(dev); fl=Md.sum(1)
    lp=F.log_softmax(lg,-1).transpose(0,1)
    ctc=F.ctc_loss(lp,T.to(dev),fl,TLn.to(dev),blank=0,reduction='mean',zero_infinity=True)
    rn=None
    if head is not None:
        Hr=H if step>=a.rnnt_detach_steps else H.detach()
        f,fl2=head.enc_proj(Hr,fl)
        rn=(rnnt_losses(head,f,fl2,seqs)/TLn.to(dev).float()).mean()
        loss=a.ctc_w*ctc+a.rnnt_w*rn
    else: loss=ctc
    gs={}
    if first and a.gstat_every>0 and head is not None and gs_ok and step>=a.rnnt_detach_steps and (step%a.gstat_every==0 or step==a.rnnt_detach_steps):
        try:
            gc=torch.autograd.grad(a.ctc_w*ctc,EP,retain_graph=True,allow_unused=True)
            gr=torch.autograd.grad(a.rnnt_w*rn,EP,retain_graph=True,allow_unused=True)
            vc=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(gc,EP)])
            vr=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(gr,EP)])
            gs=dict(gn_ctc=round(float(vc.norm()),5),gn_rnnt=round(float(vr.norm()),5),cos_ctc_rnnt=round(float(F.cosine_similarity(vc,vr,dim=0)),5)); del gc,gr,vc,vr
        except Exception as e:
            gs_ok=False; gs={}; log('statistique de gradient desactivee',repr(e)[:200]); torch.cuda.empty_cache()
    (w*loss).backward()
    return float(ctc),(float(rn) if rn is not None else 0.0),float(loss.detach()),gs
while step<a.steps:
    b=train_batches(train,a.max_sec,a.seed+epoch,a.first_long and epoch==0)
    if epoch==0: log('lots par epoque',len(b),'premier lot',len(b[0]),'duree max %.1f'%max(train[i]['dur'] for i in b[0]))
    loader=DataLoader(ds,batch_sampler=b,collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for X,M,T,TLn,seqs,ix in loader:
        if step>=a.steps: break
        fr=lrf(step)
        for gp in opt.param_groups: gp['lr']=gp['base']*fr
        oomf=False
        try:
            opt.zero_grad(set_to_none=True); ctc=rn=lossv=0.0; gs={}
            for k,(Xk,Mk,Tk,TLk,sk) in enumerate(split(X,M,seqs,a.micro)):
                wk=len(sk)/len(seqs); c_,r_,l_,g_=one(Xk,Mk,Tk,TLk,sk,step,wk,k==0)
                ctc+=wk*c_; rn+=wk*r_; lossv+=wk*l_; gs=gs or g_
        except torch.cuda.OutOfMemoryError:
            oomf=True
        if oomf:
            opt.zero_grad(set_to_none=True); _gc.collect(); torch.cuda.empty_cache(); oom+=1; skipped+=1
            log('OOM pas',step,'lot',len(seqs),'cumul',oom); jl(dict(type='oom',step=step,n=len(seqs))); step+=1
            if step in EVS:
                ev=evaluate(step); log('EVAL pas',step,json.dumps(ev)); jl(dict(type='eval',step=step,**ev))
            if step in CKS: save(step)
            continue
        if step==0:
            fz=list(model.wav2vec2_bert.feature_projection.parameters())+[p for i in range(NL) if i not in TLS for p in LAYERS[i].parameters()]
            assert all(p.grad is None for p in fz), 'couches gelees avec gradient'
            if head is not None: assert all(p.grad is not None for p in RP), 'tete transducteur sans gradient'
            log('controle gel OK')
        gne=float(torch.nn.utils.clip_grad_norm_(EP+HP,1.0))
        gnr=float(torch.nn.utils.clip_grad_norm_(RP,1.0)) if RP else 0.0
        if math.isfinite(gne) and math.isfinite(gnr) and math.isfinite(lossv): opt.step()
        else: skipped+=1
        step+=1; win.append((ctc,rn,gne,gnr))
        if gs: jl(dict(type='grad',step=step,**gs)); log('gradients pas',step,json.dumps(gs))
        if step%a.log_every==0 or step in (1,10):
            w=win[-a.log_every:]; sp=(time.time()-t0)/step
            d=dict(type='train',step=step,ctc=round(float(np.mean([x[0] for x in w])),5),rnnt=round(float(np.mean([x[1] for x in w])),5),
                gn_enc=round(float(np.mean([x[2] for x in w])),4),gn_rnnt=round(float(np.mean([x[3] for x in w])),4),lr_f=round(fr,4),s_par_pas=round(sp,3),saut=skipped,oom=oom,mem_go=round(torch.cuda.max_memory_allocated(dev)/1e9,2))
            jl(d); log('pas',step,json.dumps(d))
        if step in EVS:
            te=time.time(); ev=evaluate(step); log('EVAL pas',step,json.dumps(ev),'duree %.0fs'%(time.time()-te)); jl(dict(type='eval',step=step,**ev))
        if step in CKS: save(step)
    epoch+=1
log('FIN_TRAIN pas',step,'duree %.0fs'%(time.time()-t0),'sauts',skipped,'oom',oom)
del opt; _gc.collect(); torch.cuda.empty_cache()
model.eval()
if head is not None: head.eval()
NBI={}
if head is not None:
    NBI={x['id']:[h['text'] for h in x['hyps'] if h.get('rank32',-1)>=0] for x in pickle.load(open(a.nb,'rb'))['items']}
out=[]; R={}; td=time.time()
with torch.inference_mode():
    for k,it in enumerate(dumpset):
        w,sr=sf.read(it['path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            H=model.wav2vec2_bert(input_features=x).last_hidden_state; lg=model.lm_head(H)
        out.append(dict(id=it['id'],group=it['g'],ref=it['ref'],dur=it['dur'],lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)))
        if head is not None:
            Hf=H.float(); f,_=head.enc_proj(Hf,torch.tensor([Hf.shape[1]],device=dev)); f=f[0]
            texts=NBI.get(it['id'],[])
            sc=score_hyps(head,f,[[sym2id[c] for c in t if c in sym2id] for t in texts],chunk=2) if texts else []
            R[it['id']]=dict(greedy=ids2text(greedy(head,f)),hyps=dict(zip(texts,sc)))
        if k%500==0: log('dump',k,len(dumpset),'%.0fs'%(time.time()-td))
pickle.dump({'vocab':voc,'items':out},open(a.out+'/val_lp.pkl','wb'))
if head is not None: pickle.dump(R,open(a.out+'/rnnt_val.pkl','wb'))
log('FIN_DUMP clips',len(out),'duree %.0fs'%(time.time()-td))
print('FIN_RNNT',a.mode,flush=True)
