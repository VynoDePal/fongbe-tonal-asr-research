# Affinage controle de w2v-BERT 2.0 : --loss ctc (controle), otc (OTC-T, Kumar et al. 2026) ou crctc (CR-CTC, Yao et al. 2024).
# Meme graine, memes lots et meme RNG que train_w2v_mwer2.py (groupe de controle runs/w2v_ctcc2k).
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
import reg_lib as RL
ap=argparse.ArgumentParser()
ap.add_argument('--out',required=True); ap.add_argument('--init',default=S+'/runs/w2v/best.pt')
ap.add_argument('--loss',required=True,choices=['ctc','otc','crctc'])
ap.add_argument('--steps',type=int,default=2000); ap.add_argument('--enc-lr',type=float,default=3e-6); ap.add_argument('--head-lr',type=float,default=9e-6)
ap.add_argument('--warmup',type=int,default=50); ap.add_argument('--decay-from',type=int,default=1000)
ap.add_argument('--otc-byp-start',type=float,default=-25.0); ap.add_argument('--otc-byp-end',type=float,default=-5.0)
ap.add_argument('--otc-self-start',type=float,default=-5.0); ap.add_argument('--otc-self-end',type=float,default=-5.0); ap.add_argument('--otc-ramp',type=int,default=200)
ap.add_argument('--cr-alpha',type=float,default=0.2); ap.add_argument('--cr-mask-prob',type=float,default=0.125)
ap.add_argument('--max-sec',type=float,default=90); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-steps',default='0,100'); ap.add_argument('--ckpt-steps',default='100')
ap.add_argument('--log-every',type=int,default=10); ap.add_argument('--workers',type=int,default=5); ap.add_argument('--seed',type=int,default=20261128)
ap.add_argument('--stop-margin',type=float,default=0.002); ap.add_argument('--stop-patience',type=int,default=2)
a=ap.parse_args()
EV={int(s) for s in a.eval_steps.split(',') if s}; CK={int(s) for s in a.ckpt_steps.split(',') if s}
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
TONE=torch.tensor([i for i,s in enumerate(voc) if len(s)==1 and 0x300<=ord(s)<=0x36f],device=dev); SP=sym2id[' ']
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
bl0=train_batches(train,a.max_sec,a.seed)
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
if a.loss=='crctc':
    m0=model.config.mask_time_prob; model.config.mask_time_prob=a.cr_mask_prob
    log('CR-CTC : masquage temporel interne',m0,'->',model.config.mask_time_prob,'| longueur',model.config.mask_time_length,'trames | apply_spec_augment',model.config.apply_spec_augment,'| masquage frequentiel',model.config.mask_feature_prob,'| alpha',a.cr_alpha)
head=list(model.lm_head.parameters()); hid={id(p) for p in head}
enc=[p for p in model.parameters() if p.requires_grad and id(p) not in hid]
opt=bnb.optim.AdamW8bit([{'params':enc,'lr':0.0},{'params':head,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
def sched(step):
    w=min(1.0,(step+1)/a.warmup); d=1.0
    if a.decay_from>0 and step>=a.decay_from: d=max(0.05,1-(step-a.decay_from)/max(1,a.steps-a.decay_from))
    return a.enc_lr*w*d, a.head_lr*w*d
def otc_w(step):
    b=min(1.0,step/max(1,a.otc_ramp)); f=lambda s,e: -(abs(s)**(1-b))*(abs(e)**b)
    return f(a.otc_byp_start,a.otc_byp_end), f(a.otc_self_start,a.otc_self_end)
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
    model.eval(); torch.cuda.empty_cache(); res={}; lps={}; acc=collections.Counter()
    order=sorted(range(len(items)),key=lambda i:items[i]['dur'])
    for X,Mk,_,_,ix in DataLoader(DS(items),batch_sampler=batches_of(order,items,a.eval_sec),collate_fn=collate,num_workers=a.workers,worker_init_fn=wi):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg=model(input_features=X.to(dev,non_blocking=True),attention_mask=Mk.to(dev)).logits
        lgf=lg.float(); fl=Mk.sum(1); lpf=F.log_softmax(lgf,-1)
        e=RL.nonblank_entropy(lpf,Mk.to(dev).bool()); logV=e.pop('logV'); acc.update(e)
        for b,(i,h) in enumerate(zip(ix,decode(lgf,fl))):
            res[i]=h; lps[i]=lpf[b,:int(fl[b])].cpu().numpy().astype(np.float16)
    model.train(); torch.cuda.empty_cache()
    m=measure([(items[i]['ref'],res.get(i,'')) for i in range(len(items))])
    acc['logV']=logV
    return {k:round(float(m[k]),5) for k in KEYS if k in m}, lps, acc
def run_eval(step):
    t0=time.time(); g,lg_,eg=evaluate(valg); r,lr_,er=evaluate(valr); c=g['score']+0.5*r['score']
    tot={k:eg[k]+er[k] for k in ('wH','w','pb','pmax','n')}
    ent=dict(H_nonblank=round(tot['wH']/tot['w']/eg['logV'],5),p_blank=round(tot['pb']/tot['n'],5),p_max=round(tot['pmax']/tot['n'],5))
    its=[dict(id=x['id'],group='general',ref=x['ref'],dur=x['dur'],lp=lg_[i]) for i,x in enumerate(valg)]+[dict(id=x['id'],group='religieux',ref=x['ref'],dur=x['dur'],lp=lr_[i]) for i,x in enumerate(valr)]
    pickle.dump({'vocab':voc,'items':its,'step':step},open(a.out+'/val_lp_%d.pkl'%step,'wb'))
    log('EVAL pas',step,'general',g,'religieux',r,'critere %.5f'%c,'entropie',ent,'(%.0fs)'%(time.time()-t0))
    with open(a.out+'/eval.jsonl','a') as f: f.write(json.dumps({'step':step,'general':g,'religious':r,'crit':c,'entropie':ent})+chr(10))
    return c
saved=set()
def save_ckpt(step):
    torch.save({'model':model.state_dict(),'vocab':voc,'config':model.config.to_dict(),'kind':'w2v-bert-2.0','step':step,'args':vars(a)},a.out+'/ckpt_%d.pt'%step)
    saved.add(step); log('checkpoint sauvegarde pas',step)
best=1e9; bad=0; STOP=False
def check(step):
    global best,bad,STOP
    c=run_eval(step)
    if step in CK and step>0: save_ckpt(step)
    if c<best-1e-4: best=c; bad=0
    elif c>best+a.stop_margin:
        bad+=1; log('degradation',bad,'/',a.stop_patience,'critere %.5f vs meilleur %.5f'%(c,best))
        if bad>=a.stop_patience: STOP=True; log('arret anticipe : degradation confirmee au pas',step)
    else: bad=0
if 0 in EV: check(0)
if a.loss=='crctc':
    xs=[feats(it['path']) for it in valg[:4]]
    X,Mk,_,_,_=collate([(x,torch.tensor([1]),i) for i,x in enumerate(xs)]); X=X.to(dev); Mk=Mk.to(dev); m=Mk.bool()
    with torch.no_grad():
        model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16): l1=model(input_features=torch.cat([X,X]),attention_mask=torch.cat([Mk,Mk])).logits.float()
        model.train()
        with torch.autocast('cuda',dtype=torch.bfloat16): l2=model(input_features=torch.cat([X,X]),attention_mask=torch.cat([Mk,Mk])).logits.float()
    log('controle alignement CR-CTC | mode eval : ecart max des logits %.2e, KL/trame %.2e | mode entrainement : KL/trame %.4f, accord argmax %.4f | trames sortie %d, longueurs %s'%(float((l1[:4]-l1[4:]).abs().max()),float(RL.cr_loss(l1[:4],l1[4:],m))/float(m.sum()),float(RL.cr_loss(l2[:4],l2[4:],m))/float(m.sum()),float((l2[:4].argmax(-1)==l2[4:].argmax(-1))[m].float().mean()),l1.shape[1],Mk.sum(1).tolist()))
    del l1,l2,X,Mk
step=0; epoch=0; W=collections.defaultdict(list); skipped=0; t_start=time.time()
ds=DS(train); model.train(); torch.cuda.reset_peak_memory_stats(dev)
while step<a.steps and not STOP:
    bl=bl0 if epoch==0 else train_batches(train,a.max_sec,a.seed+epoch)
    if epoch==0: log('lots par epoque',len(bl))
    loader=DataLoader(ds,batch_sampler=bl,collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for X,Mk,T,TL,ix in loader:
        if step>=a.steps or STOP: break
        e,h=sched(step); opt.param_groups[0]['lr']=e; opt.param_groups[1]['lr']=h
        ts=time.time(); Mk=Mk.to(dev); X=X.to(dev,non_blocking=True); Td=T.to(dev); TLd=TL.to(dev)
        logstep=((step+1)%a.log_every==0) or step<3
        B=X.shape[0]; extra={}
        if a.loss=='crctc':
            M2=torch.cat([Mk,Mk])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                lg=model(input_features=torch.cat([X,X]),attention_mask=M2).logits
            lgf=lg.float(); fl2=M2.sum(1)
            lp=F.log_softmax(lgf,-1).transpose(0,1)
            TL2=torch.cat([TLd,TLd])
            nll=F.ctc_loss(lp,torch.cat([Td,Td]),fl2,TL2,blank=0,reduction='none',zero_infinity=True)/TL2.float()
            ca=nll[:B].mean(); cb=nll[B:].mean(); m=Mk.bool()
            crs=RL.cr_loss(lgf[:B],lgf[B:],m); cr=crs/TLd.sum().float()
            loss=0.5*(ca+cb)+a.cr_alpha*cr; ctc=ca; lgv=lgf[:B]
            W['ctc_b'].append(float(cb)); W['cr'].append(float(cr)); W['kl_par_trame'].append(float(crs)/float(m.sum()))
        else:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                lg=model(input_features=X,attention_mask=Mk).logits
            lgf=lg.float(); fl=Mk.sum(1); lgv=lgf
            lp=F.log_softmax(lgf,-1).transpose(0,1)
            if a.loss=='ctc':
                ctc=F.ctc_loss(lp,Td,fl,TLd,blank=0,reduction='mean',zero_infinity=True); loss=ctc
            else:
                with torch.no_grad(): nll0=F.ctc_loss(lp.detach(),Td,fl,TLd,blank=0,reduction='none',zero_infinity=True)
                ctc=(nll0/TLd.float()).mean()
                wb,ws=otc_w(step)
                tl=TL.tolist(); tg=T.tolist(); ys=[]; o=0
                for n in tl: ys.append(tg[o:o+n]); o+=n
                G=RL.build_graph(ys,len(voc),dev,torch.float32)
                if logstep: logz,occ=RL.otc_occupancy(lp,fl,G,wb,ws)
                else: logz=RL.otc_logz(lp,fl,G,wb,ws)
                ok=logz>-1e8
                loss=-(logz[ok]/TLd[ok].float()).mean()
                W['otc'].append(float(loss)); W['w_byp'].append(wb); W['w_self'].append(ws); W['otc_infaisables'].append(float((~ok).sum()))
                W['gain_logz_par_token'].append(float(((logz.detach()+nll0)/TLd.float())[ok].mean()))
                if logstep:
                    st=G['stype']; tid=G['tokid']; oc=occ.detach()
                    byp=oc[st==3]; bt=tid[st==3]; slf=oc[st==1]; ntok=float((st==2).sum())
                    tone=torch.isin(bt,TONE); spc=bt==SP; let=~(tone|spc)
                    extra=dict(byp_moy_ton=float(byp[tone].mean()) if tone.any() else None,byp_moy_lettre=float(byp[let].mean()),byp_moy_espace=float(byp[spc].mean()) if spc.any() else None,
                               byp_max=float(byp.max()),contournements_pour_100_tokens=100*float(byp.sum())/ntok,boucles_pour_100_tokens=100*float(slf.sum())/ntok,
                               part_ton_des_contournements=float(byp[tone].sum())/max(1e-12,float(byp.sum())),part_ton_des_tokens=float(tone.float().mean()))
        hent=RL.nonblank_entropy(F.log_softmax(lgv.detach(),-1),Mk.bool())
        W['H_train'].append(hent['wH']/hent['w']/hent['logV']); W['p_blank_train'].append(hent['pb']/hent['n'])
        opt.zero_grad(set_to_none=True); loss.backward()
        gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0))
        if math.isfinite(gn): opt.step()
        else: skipped+=1
        step+=1
        W['ctc'].append(float(ctc)); W['loss'].append(float(loss)); W['grad_norm'].append(gn); W['s_par_pas'].append(time.time()-ts)
        if logstep:
            rec={'step':step,'lr_e':e,'lr_h':h,'mem_go':round(torch.cuda.max_memory_allocated(dev)/1e9,2),'saut':skipped,'lot_clips':B}
            for k,v in W.items(): rec[k]=round(float(np.nanmean(v)),5) if v else None
            rec.update({k:(round(v,6) if isinstance(v,float) else v) for k,v in extra.items()})
            W=collections.defaultdict(list)
            log('PAS',json.dumps(rec))
            with open(a.out+'/train.jsonl','a') as f: f.write(json.dumps(rec)+chr(10))
        if step in EV or step in CK or step==a.steps: check(step)
    epoch+=1
if step>0 and step not in saved: save_ckpt(step)
log('FIN pas',step,'meilleur glouton %.5f'%best,'| temps entrainement hors evaluations approx %.0fs'%(time.time()-t_start))
