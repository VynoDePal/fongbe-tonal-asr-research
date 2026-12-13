# Run controle CTC + MWER de w2v-BERT 2.0 sur 1 GPU.
# Risque MWER = erreur Zindi par clip (distance en syllabes tonales / longueur de la reference), poids sqrt(L),
# normalise par une constante globale C = (somme des poids)/(nb de lots) : E[perte de risque d un lot] = somme_i w_i R_i / somme_i w_i,
# soit exactement la ponderation de la metrique Zindi (score = somme sqrt(n_i) WER_i / somme sqrt(n_i)).
# --mwer-weight 0 : groupe de controle (poursuite CTC classique, memes lots, meme graine).
# Chaque evaluation sauvegarde les log-probas de validation (val_lp_<pas>.pkl) ; checkpoints aux --lm-steps.
import os, sys, csv, json, time, random, argparse, math, collections, pickle
import numpy as np
import torch, torch.nn.functional as F
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
import bitsandbytes as bnb
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
S='/workspace/zindi'
sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import tonal_target
from score import measure, tokens
import mwer_lib as ML
ap=argparse.ArgumentParser()
ap.add_argument('--out',required=True); ap.add_argument('--init',default=S+'/runs/w2v/best.pt')
ap.add_argument('--steps',type=int,default=2000); ap.add_argument('--enc-lr',type=float,default=3e-6); ap.add_argument('--head-lr',type=float,default=9e-6)
ap.add_argument('--warmup',type=int,default=50); ap.add_argument('--decay-from',type=int,default=1000)
ap.add_argument('--mwer-weight',type=float,default=1.0); ap.add_argument('--ctc-weight',type=float,default=1.0)
ap.add_argument('--nsamples',type=int,default=48); ap.add_argument('--max-hyps',type=int,default=16); ap.add_argument('--temp',type=float,default=1.0)
ap.add_argument('--gw-rel',type=float,default=1.0); ap.add_argument('--risk-norm',default='global',choices=['global','batch'])
ap.add_argument('--max-sec',type=float,default=90); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-steps',default='0,100,200,300,400,500,750,1000,1250,1500,1750,2000'); ap.add_argument('--lm-steps',default='500,1000,1500,2000')
ap.add_argument('--log-every',type=int,default=25); ap.add_argument('--workers',type=int,default=5); ap.add_argument('--seed',type=int,default=20261128)
ap.add_argument('--stop-margin',type=float,default=0.002); ap.add_argument('--stop-patience',type=int,default=2)
a=ap.parse_args()
EV={int(s) for s in a.eval_steps.split(',') if s}; LMS={int(s) for s in a.lm_steps.split(',') if s}
dev=torch.device('cuda',0)
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
os.makedirs(a.out,exist_ok=True)
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
log('args',vars(a))
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
ck=torch.load(a.init,map_location='cpu',weights_only=False)
voc=ck['vocab']; sym2id={s:i for i,s in enumerate(voc)}
cfg=Wav2Vec2BertConfig.from_dict(ck['config'])
model=Wav2Vec2BertForCTC(cfg); model.load_state_dict(ck['model'])
log('init',a.init,'pas',ck.get('step'),'general',ck.get('general'),'religieux',ck.get('religious'))
del ck
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
def item(r,g):
    ref=r['transcription'] or ''; t=tonal_target(ref)
    return {'id':r['id'],'path':S+'/data/'+r['audio_path'],'ids':[sym2id[c] for c in t if c in sym2id],'dur':float(r['duration']),'ref':ref,'rt':tokens(ref,False),'g':g}
def nframes(n): return (1+(n-400)//160)//2 if n>=400 else 0
def feasible(it):
    ids=it['ids']; rep=sum(1 for i in range(1,len(ids)) if ids[i]==ids[i-1])
    return len(ids)>0 and nframes(int(it['dur']*16000))>=len(ids)+rep
rel=rows('Train_reliable'); bib=rows('Train_religious')
train=[item(r,'general') for r in rel if r['recommended_validation']!='1']+[item(r,'religieux') for r in bib if r['book']!='JDG']
valg=[item(r,'general') for r in rel if r['recommended_validation']=='1']
valr=[item(r,'religieux') for r in bib if r['book']=='JDG']
n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]
log('train',len(train),'/',n0,'heures %.1f'%(sum(x['dur'] for x in train)/3600),'valg',len(valg),'valr',len(valr))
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
    for c in range(0,len(idx),4000): out+=batches_of(sorted(idx[c:c+4000],key=lambda i:items[i]['dur']),items,max_sec)
    rng.shuffle(out); return out
def wclip(it): return (math.sqrt(len(it['rt']))*(a.gw_rel if it['g']=='religieux' else 1.0)) if it['rt'] else 0.0
WC=np.array([wclip(x) for x in train])
bl0=train_batches(train,a.max_sec,a.seed)
bw=np.array([WC[b].sum() for b in bl0]); CNORM=float(WC.sum())/len(bl0)
Rt=np.random.default_rng(0).random(len(train))
v_glob=float((WC*Rt).sum()/WC.sum()); v_C=float(np.mean([(WC[b]*Rt[b]).sum()/CNORM for b in bl0])); v_b=float(np.mean([(WC[b]*Rt[b]).sum()/WC[b].sum() for b in bl0]))
isrel=np.array([x['g']=='religieux' for x in train])
log('risque : normalisation',a.risk_norm,'| C %.3f'%CNORM,'| poids par lot min %.2f max %.2f cv %.3f'%(bw.min(),bw.max(),bw.std()/bw.mean()),'| part religieuse du poids %.3f (clips %.3f)'%(WC[isrel].sum()/WC.sum(),isrel.mean()))
log('controle agregation (risque aleatoire) : metrique globale %.6f | moyenne des lots / C %.6f | moyenne des lots normalises par lot %.6f'%(v_glob,v_C,v_b))
FE=SeamlessM4TFeatureExtractor.from_pretrained(S+'/model/w2v-bert-2.0')
def feats(path):
    w,sr=sf.read(path,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    x=FE(w,sampling_rate=16000,padding=False,return_tensors='np',return_attention_mask=False)['input_features'][0]
    return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
class DS(Dataset):
    def __init__(s,items): s.items=items
    def __len__(s): return len(s.items)
    def __getitem__(s,i):
        it=s.items[i]; return feats(it['path']),torch.tensor(it['ids'],dtype=torch.long),i
def collate(b):
    L=torch.tensor([x[0].shape[0] for x in b]); T=int(L.max())
    X=torch.zeros(len(b),T,b[0][0].shape[1]); M=torch.zeros(len(b),T,dtype=torch.long)
    for j,x in enumerate(b): X[j,:x[0].shape[0]]=x[0]; M[j,:x[0].shape[0]]=1
    return X,M,torch.cat([x[1] for x in b]),torch.tensor([len(x[1]) for x in b]),[x[2] for x in b]
def wi(_): torch.set_num_threads(1)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
model=model.to(dev)
head=list(model.lm_head.parameters()); hid={id(p) for p in head}
enc=[p for p in model.parameters() if p.requires_grad and id(p) not in hid]
opt=bnb.optim.AdamW8bit([{'params':enc,'lr':0.0},{'params':head,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
def sched(step):
    w=min(1.0,(step+1)/a.warmup); d=1.0
    if a.decay_from>0 and step>=a.decay_from: d=max(0.05,1-(step-a.decay_from)/max(1,a.steps-a.decay_from))
    return a.enc_lr*w*d, a.head_lr*w*d
def decode(lg,fl):
    am=lg.argmax(-1).cpu(); out=[]
    for b in range(am.shape[0]):
        s=[];prev=-1
        for i in am[b,:int(fl[b])].tolist():
            if i!=prev and i!=0: s.append(voc[i])
            prev=i
        out.append(' '.join(''.join(s).split()))
    return out
KEYS=('score','TSER','TER_conditional','segmental_SER_without_tones')
@torch.no_grad()
def evaluate(items):
    model.eval(); torch.cuda.empty_cache(); res={}; lps={}
    order=sorted(range(len(items)),key=lambda i:items[i]['dur'])
    for X,Mk,_,_,ix in DataLoader(DS(items),batch_sampler=batches_of(order,items,a.eval_sec),collate_fn=collate,num_workers=a.workers,worker_init_fn=wi):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg=model(input_features=X.to(dev,non_blocking=True),attention_mask=Mk.to(dev)).logits
        lgf=lg.float(); fl=Mk.sum(1)
        for b,(i,h) in enumerate(zip(ix,decode(lgf,fl))):
            res[i]=h; lps[i]=F.log_softmax(lgf[b,:int(fl[b])],-1).cpu().numpy().astype(np.float16)
    model.train(); torch.cuda.empty_cache()
    m=measure([(items[i]['ref'],res.get(i,'')) for i in range(len(items))])
    return {k:round(float(m[k]),5) for k in KEYS if k in m}, lps
def run_eval(step):
    t0=time.time(); g,lg_=evaluate(valg); r,lr_=evaluate(valr); c=g['score']+0.5*r['score']
    its=[dict(id=x['id'],group='general',ref=x['ref'],dur=x['dur'],lp=lg_[i]) for i,x in enumerate(valg)]+[dict(id=x['id'],group='religieux',ref=x['ref'],dur=x['dur'],lp=lr_[i]) for i,x in enumerate(valr)]
    pickle.dump({'vocab':voc,'items':its,'step':step},open(a.out+'/val_lp_%d.pkl'%step,'wb'))
    log('EVAL pas',step,'general',g,'religieux',r,'critere %.5f'%c,'(%.0fs)'%(time.time()-t0))
    with open(a.out+'/eval.jsonl','a') as f: f.write(json.dumps({'step':step,'general':g,'religious':r,'crit':c})+chr(10))
    return c
saved=set()
def save_ckpt(step):
    torch.save({'model':model.state_dict(),'vocab':voc,'config':model.config.to_dict(),'kind':'w2v-bert-2.0','step':step,'args':vars(a)},a.out+'/ckpt_%d.pt'%step)
    saved.add(step); log('checkpoint sauvegarde pas',step)
best=1e9; bad=0; STOP=False
def check(step):
    global best,bad,STOP
    c=run_eval(step)
    if step in LMS and step>0: save_ckpt(step)
    if c<best-1e-4: best=c; bad=0
    elif c>best+a.stop_margin:
        bad+=1; log('degradation',bad,'/',a.stop_patience,'critere %.5f vs meilleur %.5f'%(c,best))
        if bad>=a.stop_patience: STOP=True; log('arret anticipe : degradation confirmee au pas',step)
    else: bad=0
if 0 in EV: check(0)
step=0; epoch=0; W=collections.defaultdict(list); skipped=0
gen=torch.Generator(device=dev); gen.manual_seed(a.seed)
ds=DS(train); model.train()
while step<a.steps and not STOP:
    bl=bl0 if epoch==0 else train_batches(train,a.max_sec,a.seed+epoch)
    if epoch==0: log('lots par epoque',len(bl))
    loader=DataLoader(ds,batch_sampler=bl,collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for X,Mk,T,TL,ix in loader:
        if step>=a.steps or STOP: break
        e,h=sched(step); opt.param_groups[0]['lr']=e; opt.param_groups[1]['lr']=h
        ts=time.time(); Mk=Mk.to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg=model(input_features=X.to(dev,non_blocking=True),attention_mask=Mk).logits
        lgf=lg.float(); fl=Mk.sum(1)
        lp=F.log_softmax(lgf,-1).transpose(0,1)
        ctc=F.ctc_loss(lp,T.to(dev),fl,TL.to(dev),blank=0,reduction='mean',zero_infinity=True)
        logstep=((step+1)%a.log_every==0) or step<3
        loss=a.ctc_weight*ctc; gc=gm=None
        if a.mwer_weight>0 or logstep:
            groups=[]; tw=0.0; wrel=0.0; gsum=0.0; osum=0.0; nhs=[]; nds=[]; stds=[]; sig=0; nclip=0
            for bi,i in enumerate(ix):
                it=train[i]; rt=it['rt']
                if not rt: continue
                w=float(WC[i]); tw+=w; nclip+=1
                if it['g']=='religieux': wrel+=w
                hyps,nd,gr=ML.nbest_sample(lgf[bi,:int(fl[bi])].detach(),a.nsamples,a.max_hyps,a.temp,gen)
                errs=np.array([ML.zindi_err(rt,ML.ids2text(hh,voc)) for hh in hyps]) if hyps else np.array([1.0])
                gsum+=w*ML.zindi_err(rt,ML.ids2text(gr,voc)); osum+=w*float(errs.min())
                nhs.append(len(hyps)); nds.append(nd); stds.append(float(errs.std()))
                if len(hyps)>=2 and errs.max()>errs.min(): groups.append((bi,hyps,errs,w)); sig+=1
            mw,mst=ML.mwer_loss(lp,fl,groups,CNORM if a.risk_norm=='global' else max(tw,1e-9))
            if a.mwer_weight>0: loss=loss+a.mwer_weight*mw
            W['mwer'].append(float(mw)); W['exp_err'].append(mst.get('exp_err',float('nan'))); W['greedy_err'].append(gsum/max(tw,1e-9)); W['oracle16_err'].append(osum/max(tw,1e-9))
            W['hyps'].append(float(np.mean(nhs)) if nhs else 0.0); W['distinct_49'].append(float(np.mean(nds)) if nds else 0.0); W['err_std'].append(float(np.mean(stds)) if stds else 0.0)
            W['signal'].append(sig/max(nclip,1)); W['rel_w'].append(wrel/max(tw,1e-9)); W['batch_w_over_C'].append(tw/CNORM); W['finite'].append(float(mst.get('finite',True)))
            if logstep:
                gc=torch.autograd.grad(ctc,lgf,retain_graph=True)[0].norm().item()
                gm=torch.autograd.grad(mw,lgf,retain_graph=True)[0].norm().item() if groups else 0.0
        opt.zero_grad(set_to_none=True); loss.backward()
        gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0))
        if math.isfinite(gn): opt.step()
        else: skipped+=1
        step+=1
        W['ctc'].append(float(ctc)); W['loss'].append(float(loss)); W['grad_norm'].append(gn); W['s_par_pas'].append(time.time()-ts)
        if logstep:
            rec={'step':step,'lr_e':e,'lr_h':h,'grad_logits_ctc':gc,'grad_logits_mwer':gm,'mem_go':round(torch.cuda.max_memory_allocated(dev)/1e9,2),'saut':skipped}
            for k,v in W.items(): rec[k]=round(float(np.nanmean(v)),5) if v else None
            W=collections.defaultdict(list)
            log('PAS',json.dumps(rec))
            with open(a.out+'/train.jsonl','a') as f: f.write(json.dumps(rec)+chr(10))
        if step in EV or step in LMS or step==a.steps: check(step)
    epoch+=1
if step>0 and step not in saved: save_ckpt(step)
log('FIN pas',step,'meilleur glouton %.5f'%best)
