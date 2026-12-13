# Affinage de SenseVoiceSmall (encodeur SAN-M 50+20 blocs, 234M, pre-entraine supervise) sur le fongbe : tete CTC caracteres
# (36 symboles) apres surechantillonnage x2 (60 ms -> 30 ms) ; brouillons syllabes sans tons a des blocs intermediaires avec
# reinjection (Self-Conditioned CTC, reinjection initialisee a zero). Memes donnees, meme filtre, memes lots (meme graine) et
# meme evaluation Zindi que w2vsc / w2vsy. DDP 2 GPU, AdamW8bit, plateau + arret anticipe, reprise complete (out/state.pt).
import os, sys, csv, json, time, math, random, argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.utils.checkpoint import checkpoint
import bitsandbytes as bnb
S='/workspace/zindi'
sys.path.insert(0,S+'/official')
from syllabify import tonal_target
from score import measure
sys.path.append(S+'/scripts')
import scctc_h
import sv_int8 as SVI
from sv_enc import sequence_mask

ap=argparse.ArgumentParser()
ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=500)
ap.add_argument('--enc-lr',type=float,default=5e-5)
ap.add_argument('--head-lr',type=float,default=5e-4)
ap.add_argument('--syl-lr',type=float,default=5e-4)
ap.add_argument('--freeze-steps',type=int,default=500)
ap.add_argument('--warmup',type=int,default=500)
ap.add_argument('--max-sec',type=float,default=90)
ap.add_argument('--max-utt',type=float,default=30)
ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-every',type=int,default=1000)
ap.add_argument('--eval-limit',type=int,default=0)
ap.add_argument('--val-books',default='JDG')
ap.add_argument('--seed',type=int,default=20261204)
ap.add_argument('--workers',type=int,default=6)
ap.add_argument('--log-every',type=int,default=100)
ap.add_argument('--extra-labels',default='')
ap.add_argument('--extra-csv',default='')
ap.add_argument('--plateau',action='store_true')
ap.add_argument('--patience',type=int,default=3)
ap.add_argument('--decay-steps',type=int,default=5000)
ap.add_argument('--min-steps',type=int,default=0)
ap.add_argument('--resume',action='store_true')
ap.add_argument('--ckpt-layers',action='store_true')
ap.add_argument('--spec',type=int,default=1)
ap.add_argument('--syl-taps',default='12,35,58')
ap.add_argument('--syl-weight',type=float,default=0.15)
ap.add_argument('--syl-vocab',required=True)
ap.add_argument('--src',default=S+'/model/SenseVoiceSmall')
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
    return {'path':S+'/data/'+r['audio_path'],'ids':[sym2id[c] for c in t if c in sym2id],'dur':float(r['duration']),'ref':r['transcription'] or ''}
def nframes(n):
    # filtre identique a w2vsc / w2vsy (trames de 20 ms) pour garder exactement les memes lots
    return (1+(n-400)//160)//2 if n>=400 else 0
def need(ids): return len(ids)+sum(1 for i in range(1,len(ids)) if ids[i]==ids[i-1])
def feasible(it): return len(it['ids'])>0 and nframes(int(it['dur']*16000))>=need(it['ids'])
def nfr_sv(n):
    # fbank 25/10 ms puis LFR /6 (60 ms), sortie caracteres surechantillonnee x2 (30 ms)
    t=1+(n-400)//160 if n>=400 else 0
    return 2*((t+5)//6)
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
for x in train:
    x['sids']=[SYLI.get(s,1) for s in scctc_h.syl_bases(x['ref'])]
    F30=nfr_sv(int(x['dur']*16000)); x['i30']=need(x['ids'])>F30; x['is60']=need(x['sids'])>F30//2
_ns=sum(len(x['sids']) for x in train)
log('syllabes vocab',len(SYLV),'cibles moyennes %.2f'%(_ns/max(1,len(train))),'inconnues %.4f'%(sum(1 for x in train for s in x['sids'] if s==1)/max(1,_ns)))
log('train',len(train),'/',n0,'heures %.1f'%(sum(x['dur'] for x in train)/3600),'valg',len(valg),'valr',len(valr),
    'infaisables_caracteres_30ms',sum(x['i30'] for x in train),'infaisables_syllabes_60ms',sum(x['is60'] for x in train))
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

CMVN=SVI.load_cmvn(a.src+'/am.mvn')
def specaug(x):
    # masques adaptes aux trames LFR de 60 ms (config.yaml : frequence 0-30 bandes, temps 0-12 trames)
    T=x.shape[0]; x=x.clone(); v=x.view(T,7,80)
    w=random.randint(0,30); f=random.randint(0,80-w); v[:,:,f:f+w]=0
    for _ in range(max(1,T//84)):
        w=random.randint(0,min(12,T//10)); t=random.randint(0,max(0,T-w)); x[t:t+w]=0
    return x
def feats(path,aug):
    w,sr=sf.read(path,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    assert sr==16000, sr
    x=SVI.features(w,CMVN)[0].contiguous()
    return specaug(x) if aug else x
class DS(Dataset):
    def __init__(s,items,aug): s.items=items; s.aug=aug
    def __len__(s): return len(s.items)
    def __getitem__(s,i):
        it=s.items[i]; x=feats(it['path'],s.aug)
        return x,torch.tensor(it['ids'],dtype=torch.long),i
def collate(b):
    L=torch.tensor([x[0].shape[0] for x in b]); T=int(L.max())
    X=torch.zeros(len(b),T,b[0][0].shape[1])
    for j,x in enumerate(b): X[j,:x[0].shape[0]]=x[0]
    return X,L,torch.cat([x[1] for x in b]),torch.tensor([len(x[1]) for x in b]),[x[2] for x in b]
def wi(_): torch.set_num_threads(1)

class SVFon(nn.Module):
    def __init__(s,nvoc,nsyl,taps,ckpt=False):
        super().__init__()
        s.encoder=SVI.SenseVoiceEncoderSmall(input_size=560,**SVI.ENC)
        s.embed=nn.Embedding(16,560)
        D=512
        s.up=nn.Linear(D,2*D); s.up_norm=nn.LayerNorm(D); s.head=nn.Linear(D,nvoc)
        s.syl_norm=nn.LayerNorm(D); s.syl_head=nn.Linear(D,nsyl); s.syl_cond=nn.Linear(nsyl,D)
        s.taps=tuple(taps); s.ckpt=ckpt
        s.register_buffer('qids',torch.tensor([SVI.QUERIES],dtype=torch.long),persistent=False)
        with torch.no_grad():
            s.up.weight.normal_(0,0.02); s.up.weight[:D]+=torch.eye(D); s.up.weight[D:]+=torch.eye(D); s.up.bias.zero_()
            nn.init.zeros_(s.syl_cond.weight); nn.init.zeros_(s.syl_cond.bias)
    def forward(s,x,n):
        B=x.shape[0]; enc=s.encoder
        q=s.embed(s.qids.expand(B,-1)).to(x.dtype)
        x=torch.cat([q,x],1); n=n+4
        masks=sequence_mask(n,maxlen=x.shape[1],device=x.device)[:,None,:]
        keep=masks.transpose(1,2)
        x=x*enc.output_size()**0.5
        x=enc.embed(x)
        layers=list(enc.encoders0)+list(enc.encoders)+list(enc.tp_encoders); n1=len(enc.encoders0)+len(enc.encoders)
        syl=[]
        for i,Lr in enumerate(layers):
            if s.ckpt and s.training: x=checkpoint(lambda y,Lr=Lr,m=masks: Lr(y,m)[0],x,use_reentrant=False)
            else: x=Lr(x,masks)[0]
            if i+1==n1: x=enc.after_norm(x)
            if i+1 in s.taps:
                sl=s.syl_head(s.syl_norm(x)); syl.append(sl[:,4:])
                x=x+(s.syl_cond(torch.softmax(sl.float(),-1))*keep).to(x.dtype)
        x=enc.tp_norm(x)
        h=x[:,4:]; T=h.shape[1]; D=h.shape[-1]
        u=s.up(h).reshape(B,T,2,D).reshape(B,2*T,D)
        return s.head(s.up_norm(u)), 2*(n-4), syl

if rank==0:
    for it in train[:3]:
        x=feats(it['path'],False); log('controle trames lfr',tuple(x.shape),'sortie_formule',nfr_sv(sf.info(it['path']).frames),'= 2 x',x.shape[0])

torch.manual_seed(a.seed)
taps=[int(t) for t in a.syl_taps.split(',') if t]; assert taps and all(1<=t<70 for t in taps), taps
model=SVFon(len(voc),len(SYLV),taps,a.ckpt_layers)
_sd=SVI.load_src(a.src); _keep={k:v for k,v in _sd.items() if not k.startswith('ctc.')}; del _sd
_mk=model.load_state_dict(_keep,strict=False)
assert not _mk.unexpected_keys,_mk.unexpected_keys
assert all(k.split('.')[0] in ('up','up_norm','head','syl_norm','syl_head','syl_cond') for k in _mk.missing_keys),_mk.missing_keys
log('cles pre-entrainees chargees',len(_keep),'nouvelles',len(_mk.missing_keys),'syl_taps',taps,'syl_n',len(SYLV),'poids',a.syl_weight); del _keep
model=model.to(dev)
ddp=DDP(model,device_ids=[rank],gradient_as_bucket_view=True); ddp.register_comm_hook(None,default_hooks.bf16_compress_hook)
enc=list(model.encoder.parameters())+list(model.embed.parameters())
head=list(model.up.parameters())+list(model.up_norm.parameters())+list(model.head.parameters())
SYLP=list(model.syl_norm.parameters())+list(model.syl_head.parameters())+list(model.syl_cond.parameters())
assert len(enc)+len(head)+len(SYLP)==len(list(model.parameters()))
log('parametres encodeur %.1fM tete %.3fM syllabes %.3fM'%(sum(p.numel() for p in enc)/1e6,sum(p.numel() for p in head)/1e6,sum(p.numel() for p in SYLP)/1e6))
opt=bnb.optim.AdamW8bit([{'params':enc,'lr':0.0},{'params':head,'lr':0.0},{'params':SYLP,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
DECAY=[None]
def sched(step):
    if a.plateau:
        if DECAY[0] is None and step>=a.steps-a.decay_steps: DECAY[0]=a.steps-a.decay_steps
        dec=1.0 if DECAY[0] is None else max(0.05,1-(step-DECAY[0])/a.decay_steps)
    else:
        dec=max(0.05,1-step/a.steps)
    h=a.head_lr*min(1.0,(step+1)/a.warmup)*dec
    e=0.0 if step<a.freeze_steps else a.enc_lr*min(1.0,(step-a.freeze_steps+1)/a.warmup)*dec
    return e,h

def decode(lg,ol):
    am=lg.argmax(-1).cpu(); out=[]
    for b in range(am.shape[0]):
        s=[];prev=-1
        for i in am[b,:int(ol[b])].tolist():
            if i!=prev and i!=0: s.append(voc[i])
            prev=i
        out.append(' '.join(''.join(s).split()))
    return out
@torch.no_grad()
def evaluate(items):
    model.eval(); torch.cuda.empty_cache()
    order=sorted(range(len(items)),key=lambda i:items[i]['dur'])
    mine=batches_of(order,items,a.eval_sec)[rank::world]; res={}; st=[0,0]
    if mine:
        for X,L,_,_,ix in DataLoader(DS(items,False),batch_sampler=mine,collate_fn=collate,num_workers=a.workers,worker_init_fn=wi):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                lg,ol,_=model(X.to(dev,non_blocking=True),L.to(dev))
            am=lg.argmax(-1)
            for b in range(am.shape[0]): st[0]+=int((am[b,:int(ol[b])]!=0).sum()); st[1]+=int(ol[b])
            for i,hh in zip(ix,decode(lg.float(),ol)): res[i]=hh
    torch.cuda.empty_cache()
    allr=[None]*world; dist.all_gather_object(allr,(res,st)); model.train()
    merged={}; nb=0; tot=0
    for r,s_ in allr: merged.update(r); nb+=s_[0]; tot+=s_[1]
    pairs=[(items[i]['ref'],merged.get(i,'')) for i in range(len(items))]
    m=measure(pairs)
    out={k:round(float(m[k]),5) for k in ('score','TSER','TER_conditional') if k in m}
    hl=sum(len(h) for _,h in pairs); rl=sum(len(' '.join(r.split())) for r,_ in pairs)
    al=dict(non_blanc=round(nb/max(1,tot),4),ratio_longueur=round(hl/max(1,rl),4),vides=sum(1 for _,h in pairs if not h))
    return out,al,pairs

bad=0; STOP=False; step=0; epoch=0; best=1e9; t0=time.time(); hist=[]; histf=[]; histsy=[]; audio=0.0; skipped=0; eb=0; ninf=0; nitems=0
SP=a.out+'/state.pt'
if a.resume and os.path.exists(SP):
    st=torch.load(SP,map_location='cpu',weights_only=False)
    model.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
    step=st['step']; epoch=st['epoch']; eb=st['eb']; best=st['best']; bad=st['bad']; audio=st['audio']; skipped=st['skipped']; STOP=st['stop']; DECAY[0]=st['decay']; t0=time.time()-st['elapsed']
    del st; torch.manual_seed(a.seed+1000003*rank+step)
    log('reprise pas',step,'epoque',epoch,'lot',eb,'meilleur',best,'sans_gain',bad,'decroissance',DECAY[0],'arret',STOP)
dist.barrier()
CFG={'syl_taps':taps,'syl_n':len(SYLV),'up':2,'enc':SVI.ENC,'queries':SVI.QUERIES}
def save_state():
    if rank==0:
        torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'step':step,'epoch':epoch,'eb':eb,'best':best,'bad':bad,'audio':audio,'skipped':skipped,'stop':STOP,'decay':DECAY[0],'elapsed':time.time()-t0,'args':vars(a)},SP+'.tmp'); os.replace(SP+'.tmp',SP)
    dist.barrier()
ds=DS(train,bool(a.spec)); model.train()
while step<a.steps and not STOP:
    b=train_batches(train,a.max_sec,a.seed+epoch); nb=len(b)//world*world
    if epoch==0: log('batches par epoque',nb,'soit',nb//world,'pas')
    loader=DataLoader(ds,batch_sampler=b[rank:nb:world][eb:],collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for X,L,T,TL,ix in loader:
        if step>=a.steps or STOP: break
        e,h=sched(step); opt.param_groups[0]['lr']=e; opt.param_groups[1]['lr']=h; opt.param_groups[2]['lr']=h*a.syl_lr/a.head_lr
        L=L.to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg,ol,syl=ddp(X.to(dev,non_blocking=True),L)
        TT=T.to(dev); TLL=TL.to(dev)
        lf=F.ctc_loss(F.log_softmax(lg.float(),-1).transpose(0,1),TT,ol,TLL,blank=0,reduction='mean',zero_infinity=True)
        _S=[train[i]['sids'] for i in ix]; ST=torch.tensor([s for q in _S for s in q],dtype=torch.long,device=dev); SLN=torch.tensor([len(q) for q in _S],dtype=torch.long,device=dev)
        ls=sum(F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),ST,L,SLN,blank=0,reduction='mean',zero_infinity=True) for z in syl)/len(syl)
        loss=lf+a.syl_weight*ls
        opt.zero_grad(set_to_none=True); loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped+=1
        ninf+=sum(1 for i in ix if train[i]['i30']); nitems+=len(ix)
        step+=1; eb+=1; audio+=float(L.sum())*0.06; hist.append(loss.item()); histf.append(lf.item()); histsy.append(ls.item())
        if step%a.log_every==0 or step in (1,5,10):
            el=time.time()-t0
            with torch.no_grad():
                am=lg.detach().argmax(-1); vm=torch.arange(am.shape[1],device=dev)[None]<ol[:,None]
                blank=float(((am==0)&vm).sum())/max(1,float(vm.sum()))
            log('pas',step,'ep',epoch,'perte %.3f'%(sum(hist[-a.log_every:])/len(hist[-a.log_every:])),'finale %.3f'%(sum(histf[-a.log_every:])/len(histf[-a.log_every:])),'syl %.3f'%(sum(histsy[-a.log_every:])/len(histsy[-a.log_every:])),'gn %.2f'%float(gn),'lr_e %.2e lr_h %.2e'%(e,h),'%.2fs/pas'%(el/step),'audio %.1fh(x%d)'%(audio/3600,world),'mem %.1fGo'%(torch.cuda.max_memory_allocated(dev)/1e9),'saut',skipped,'blanc %.3f'%blank,'infaisables %d/%d'%(ninf,nitems))
        if step%a.eval_every==0 or step==a.steps:
            g,ga,gp=evaluate(valg); r,ra,_=evaluate(valr)
            log('EVAL pas',step,'general',g,'religieux',r)
            log('ALIGN pas',step,'general',ga,'religieux',ra)
            for ref,hyp in [p for p in gp if len(p[0])>40][:2]: log('EXEMPLE ref',ref[:160],'|| hyp',hyp[:160])
            crit=g['score']+0.5*r['score']; improved=crit<best-1e-4
            if improved: best=crit; bad=0
            else: bad+=1
            if a.plateau and DECAY[0] is None and bad>=a.patience and step>=a.min_steps: DECAY[0]=step; log('stagnation',bad,'evaluations : decroissance du taux sur',a.decay_steps,'pas a partir du pas',step)
            if a.plateau and DECAY[0] is not None and step>=DECAY[0]+a.decay_steps: STOP=True; log('arret anticipe au pas',step)
            if rank==0:
                with open(a.out+'/metrics.jsonl','a') as f: f.write(json.dumps({'step':step,'general':g,'religious':r,'align_general':ga,'align_religious':ra,'time_s':time.time()-t0})+chr(10))
                if improved:
                    torch.save({'model':model.state_dict(),'vocab':voc,'config':CFG,'kind':'sensevoice-small','step':step,'general':g,'religious':r,'args':vars(a)},a.out+'/best.pt'); log('meilleur sauvegarde',best)
            dist.barrier(); save_state()
    epoch+=1; eb=0
if rank==0: log('FIN meilleur',best)
dist.destroy_process_group()
