# Essai Joint CTC/Attention sur W2V-BERT (runs/w2v/best.pt) avec degel des N dernieres couches.
#   A : poursuite CTC seule, memes couches degelees.
#   B : CTC + attention (Mini-AED B 4x256 reutilise), perte ctc_w*CTC + att_w*CE.
#   C : Mini-AED poursuivi sur encodeur entierement gele (meme budget, memes lots).
# Couches gelees en mode evaluation ; masquage temporel explicite identique pour A, B et C.
# Evaluation pendant l'entrainement sur l'ensemble de reglage uniquement ; ensemble de confirmation jamais charge.
import os, sys, csv, json, time, random, argparse, math, pickle, unicodedata
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
from torch.utils.data import Dataset, DataLoader
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import tonal_target
from score import measure
from aed_lib import MiniAED, V, pad_targets
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig, SeamlessM4TFeatureExtractor
ap=argparse.ArgumentParser()
ap.add_argument('--mode',choices=['A','B','C'],required=True); ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=500); ap.add_argument('--unfreeze',type=int,default=4)
ap.add_argument('--enc-lr',type=float,default=5e-6); ap.add_argument('--head-lr',type=float,default=1e-5); ap.add_argument('--dec-lr',type=float,default=3e-4)
ap.add_argument('--warmup',type=int,default=50); ap.add_argument('--decay-from',type=int,default=0)
ap.add_argument('--ctc-w',type=float,default=0.8); ap.add_argument('--att-w',type=float,default=0.2)
ap.add_argument('--max-sec',type=float,default=90); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-steps',default='0,250,500'); ap.add_argument('--ckpt-steps',default='500')
ap.add_argument('--log-every',type=int,default=25); ap.add_argument('--gstat-every',type=int,default=25)
ap.add_argument('--seed',type=int,default=20261128); ap.add_argument('--workers',type=int,default=6)
ap.add_argument('--enc-mask',type=float,default=0.05); ap.add_argument('--label-smooth',type=float,default=0.1)
ap.add_argument('--init',default=S+'/runs/w2v/best.pt'); ap.add_argument('--dec-init',default=S+'/runs/aed_B/ckpt_1500.pt')
ap.add_argument('--split',default=S+'/diag_probe/split.json'); ap.add_argument('--eval-limit',type=int,default=0)
ap.add_argument('--dump',action='store_true'); ap.add_argument('--dump-limit',type=int,default=0)
a=ap.parse_args()
dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out,exist_ok=True)
EVS={int(x) for x in a.eval_steps.split(',') if x}; CKS={int(x) for x in a.ckpt_steps.split(',') if x}
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
def jl(d):
    with open(a.out+'/metrics.jsonl','a') as f: f.write(json.dumps(d)+chr(10))
log('args',vars(a))
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
TONE=torch.tensor([i for i,s in enumerate(voc) if len(s)==1 and unicodedata.combining(s)],dtype=torch.long,device=dev)
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious'); INFO={r['id']:r for r in rel+bib}
def item(r,g=''):
    t=tonal_target(r['transcription'] or '')
    return dict(id=r['id'],g=g,path=S+'/data/'+r['audio_path'],ids=[sym2id[c] for c in t if c in sym2id],dur=float(r['duration']),ref=r['transcription'] or '')
def nframes(n): return (1+(n-400)//160)//2 if n>=400 else 0
def feasible(it):
    ids=it['ids']; rep=sum(1 for i in range(1,len(ids)) if ids[i]==ids[i-1])
    return len(ids)>0 and nframes(int(it['dur']*16000))>=len(ids)+rep
train=[item(r) for r in rel if r['recommended_validation']!='1']+[item(r) for r in bib if r['book']!='JDG']
n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]
SPL=json.load(open(a.split))
tune=[item(INFO[c['id']],c['group']) for c in SPL['val'] if c['split']=='tune']
test=[item(INFO[c['id']],c['group']) for c in SPL['val'] if c['split']=='test']
conf={c['id'] for c in SPL['val'] if c['split']=='confirm'}
assert not conf & {x['id'] for x in tune+test}, 'confirmation dans reglage/test'
dumpset=tune+test
if a.dump_limit: h=a.dump_limit//2; dumpset=tune[:h]+test[:a.dump_limit-h]
if a.eval_limit: tune=random.Random(0).sample(tune,min(a.eval_limit,len(tune)))
log('train',len(train),'/',n0,'heures %.1f'%(sum(x['dur'] for x in train)/3600),'reglage',len(tune),'dump',len(dumpset) if a.dump else 0,'confirmation non chargee',len(conf))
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
    seqs=[x[1] for x in b]; yi,yo=pad_targets(seqs)
    return X,M,torch.cat([torch.tensor(s,dtype=torch.long) for s in seqs]),torch.tensor([len(s) for s in seqs]),yi,yo,[x[2] for x in b]
def wi(_): torch.set_num_threads(1)
def time_mask(M):
    if a.enc_mask<=0: return None
    B,T=M.shape; mk=torch.zeros(B,T,dtype=torch.bool)
    for j in range(B):
        n=int(M[j].sum()); k=max(1,int(round(a.enc_mask*n/10)))
        for _ in range(k): s0=random.randint(0,max(0,n-10)); mk[j,s0:min(n,s0+10)]=True
    return mk
ck=torch.load(a.init,map_location='cpu',weights_only=False); cfg=Wav2Vec2BertConfig.from_dict(ck['config'])
model=Wav2Vec2BertForCTC(cfg); model.load_state_dict(ck['model']); log('init',a.init,'pas',ck.get('step')); del ck
model.to(dev)
for p in model.parameters(): p.requires_grad_(False)
LAYERS=model.wav2vec2_bert.encoder.layers; NL=len(LAYERS)
TL=list(range(NL-a.unfreeze,NL)) if a.mode in 'AB' else []; TLS=set(TL)
for i in TL:
    for p in LAYERS[i].parameters(): p.requires_grad_(True)
if a.mode in 'AB':
    for p in model.lm_head.parameters(): p.requires_grad_(True)
EP=[p for i in TL for p in LAYERS[i].parameters()]; HP=list(model.lm_head.parameters()) if a.mode in 'AB' else []
dec=None; DCFG=None; DP=[]
if a.mode in 'BC':
    dk=torch.load(a.dec_init,map_location='cpu',weights_only=False); DCFG=dk['cfg']; dec=MiniAED(**DCFG); dec.load_state_dict(dk['model'])
    log('decodeur repris',a.dec_init,'pas',dk['step'],DCFG); del dk
    dec.to(dev); DP=list(dec.parameters())
log('couches degelees',TL,'encodeur %.1fM tete %d decodeur %.2fM'%(sum(p.numel() for p in EP)/1e6,sum(p.numel() for p in HP),sum(p.numel() for p in DP)/1e6))
groups=[]
if EP: groups.append({'params':EP,'lr':0.0,'base':a.enc_lr})
if HP: groups.append({'params':HP,'lr':0.0,'base':a.head_lr})
if DP: groups.append({'params':DP,'lr':0.0,'base':a.dec_lr})
opt=torch.optim.AdamW(groups,betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
def lrf(step):
    f=min(1.0,(step+1)/a.warmup)
    if a.decay_from and step>=a.decay_from: f*=max(0.05,1-(step-a.decay_from)/max(1,a.steps-a.decay_from))
    return f
def set_train_modes():
    model.eval()
    for i in TL: LAYERS[i].train()
    if a.mode in 'AB': model.dropout.train()
    if dec is not None: dec.train()
def fwd(X,M,mi,grad,need_lg=True):
    ctx=torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast('cuda',dtype=torch.bfloat16):
        kw=dict(input_features=X.to(dev,non_blocking=True),attention_mask=M.to(dev))
        if mi is not None: kw['mask_time_indices']=mi.to(dev)
        H=model.wav2vec2_bert(**kw).last_hidden_state
        lg=model.lm_head(model.dropout(H)) if need_lg else None
    return H.float(),(lg.float() if lg is not None else None)
@torch.no_grad()
def evaluate():
    model.eval()
    if dec is not None: dec.eval()
    order=sorted(range(len(tune)),key=lambda i:tune[i]['dur']); bat=batches_of(order,tune,a.eval_sec)
    hyp={}; st=dict.fromkeys(['nll','tok','cor','ttok','tcor'],0.0)
    for X,M,T,TLn,yi,yo,ix in DataLoader(DS(tune),batch_sampler=bat,collate_fn=collate,num_workers=min(a.workers,4),worker_init_fn=wi):
        H,lg=fwd(X,M,None,False,True)
        am=lg.argmax(-1).cpu(); fl=M.sum(1)
        for b,i in enumerate(ix):
            s=[];prev=-1
            for t in am[b,:int(fl[b])].tolist():
                if t!=prev and t!=0: s.append(voc[t])
                prev=t
            hyp[i]=' '.join(''.join(s).split())
        if dec is not None:
            yi=yi.to(dev); yo=yo.to(dev); Md=M.to(dev).bool(); lgd=dec(yi,dec.cross_kv(H),Md[:,None,None,:]).float()
            g=torch.log_softmax(lgd,-1).gather(-1,yo.clamp(min=0)[...,None])[...,0]; v=yo>=0; tm=v&torch.isin(yo,TONE); pr=lgd.argmax(-1)
            st['nll']-=float(g[v].sum()); st['tok']+=int(v.sum()); st['cor']+=int((pr==yo)[v].sum()); st['ttok']+=int(tm.sum()); st['tcor']+=int((pr==yo)[tm].sum())
    o={}
    for gname in ('general','religieux'):
        idx=[i for i in range(len(tune)) if tune[i]['g']==gname]
        if idx:
            m=measure([(tune[i]['ref'],hyp[i]) for i in idx]); o[gname]=round(float(m['score']),5); o['TER_cond_'+gname]=round(float(m['TER_conditional']),5)
    o['composite']=round(o.get('general',0)+0.5*o.get('religieux',0),5)
    if st['tok']: o.update(aed_nll=round(st['nll']/st['tok'],5),aed_acc=round(st['cor']/st['tok'],5),aed_acc_ton=round(st['tcor']/max(1,st['ttok']),5))
    set_train_modes(); return o
def save(step):
    if a.mode in 'AB':
        torch.save(dict(model=model.state_dict(),config=model.config.to_dict(),vocab=voc,kind='w2v-bert-2.0',step=step,mode=a.mode,args=vars(a)),a.out+'/ckpt_%d.pt'%step)
    if dec is not None:
        torch.save(dict(model=dec.state_dict(),cfg=DCFG,step=step,mode='J' if a.mode=='B' else 'C',args=vars(a)),a.out+'/dec_%d.pt'%step)
    log('checkpoint',step)
set_train_modes()
if 0 in EVS:
    ev=evaluate(); log('EVAL pas 0',json.dumps(ev)); jl(dict(type='eval',step=0,**ev))
ds=DS(train); step=0; epoch=0; t0=time.time(); win=[]; skipped=0
while step<a.steps:
    b=train_batches(train,a.max_sec,a.seed+epoch)
    if epoch==0: log('lots par epoque',len(b),'premiers lots',b[0][:3],b[1][:3])
    loader=DataLoader(ds,batch_sampler=b,collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for X,M,T,TLn,yi,yo,ix in loader:
        if step>=a.steps: break
        f=lrf(step)
        for gp in opt.param_groups: gp['lr']=gp['base']*f
        mi=time_mask(M)
        H,lg=fwd(X,M,mi,a.mode!='C',a.mode!='C')
        Md=M.to(dev); fl=Md.sum(1); ctc=None; att=None; acc=(0,0)
        if a.mode!='C':
            lp=F.log_softmax(lg,-1).transpose(0,1)
            ctc=F.ctc_loss(lp,T.to(dev),fl,TLn.to(dev),blank=0,reduction='mean',zero_infinity=True)
        if dec is not None:
            yi_=yi.to(dev); yo_=yo.to(dev); lgd=dec(yi_,dec.cross_kv(H),Md.bool()[:,None,None,:]).float()
            att=F.cross_entropy(lgd.reshape(-1,V),yo_.reshape(-1),ignore_index=-100,label_smoothing=a.label_smooth)
            v=yo_>=0; acc=(int(((lgd.argmax(-1)==yo_)&v).sum()),int(v.sum()))
        loss=ctc if a.mode=='A' else (a.ctc_w*ctc+a.att_w*att if a.mode=='B' else att)
        opt.zero_grad(set_to_none=True); gs={}
        if a.mode=='B' and (step%a.gstat_every==0 or step<3):
            gc=torch.autograd.grad(a.ctc_w*ctc,EP,retain_graph=True,allow_unused=True)
            ga=torch.autograd.grad(a.att_w*att,EP,retain_graph=True,allow_unused=True)
            vc=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(gc,EP)])
            va=torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g,p in zip(ga,EP)])
            gs=dict(gn_ctc=round(float(vc.norm()),5),gn_att=round(float(va.norm()),5),cos_ctc_att=round(float(F.cosine_similarity(vc,va,dim=0)),5)); del gc,ga,vc,va
        loss.backward()
        if step==0:
            fz=list(model.wav2vec2_bert.feature_projection.parameters())+[p for i in range(NL) if i not in TLS for p in LAYERS[i].parameters()]
            assert all(p.grad is None for p in fz), 'couches gelees avec gradient'
            if a.mode=='C': assert all(p.grad is None for p in model.parameters()), 'encodeur non gele en C'
            log('controle gel OK')
        gne=float(torch.nn.utils.clip_grad_norm_(EP+HP,1.0)) if EP else 0.0
        gnd=float(torch.nn.utils.clip_grad_norm_(DP,1.0)) if DP else 0.0
        if math.isfinite(gne) and math.isfinite(gnd): opt.step()
        else: skipped+=1
        step+=1; win.append((float(ctc) if ctc is not None else 0.0,float(att) if att is not None else 0.0,acc[0],acc[1],gne,gnd))
        if gs: jl(dict(type='grad',step=step,**gs)); log('gradients pas',step,json.dumps(gs))
        if step%a.log_every==0 or step in (1,10):
            w=win[-a.log_every:]; sp=(time.time()-t0)/step
            d=dict(type='train',step=step,ctc=round(float(np.mean([x[0] for x in w])),5),att=round(float(np.mean([x[1] for x in w])),5),acc_aed=round(sum(x[2] for x in w)/max(1,sum(x[3] for x in w)),5),
                gn_enc=round(float(np.mean([x[4] for x in w])),4),gn_dec=round(float(np.mean([x[5] for x in w])),4),lr_f=round(f,4),s_par_pas=round(sp,3),saut=skipped,mem_go=round(torch.cuda.max_memory_allocated(dev)/1e9,2))
            jl(d); log('pas',step,json.dumps(d))
        if step in EVS:
            te=time.time(); ev=evaluate(); log('EVAL pas',step,json.dumps(ev),'duree %.0fs'%(time.time()-te)); jl(dict(type='eval',step=step,**ev))
        if step in CKS: save(step)
    epoch+=1
log('FIN_TRAIN pas',step,'duree %.0fs'%(time.time()-t0),'sauts',skipped)
if a.dump and a.mode in 'AB':
    model.eval(); out=[]; ref={}
    if os.path.exists(S+'/lm/val_logprobs_w2v.pkl'):
        ref={x['id']:x['lp'] for x in pickle.load(open(S+'/lm/val_logprobs_w2v.pkl','rb'))['items']}
    agr=[]; td=time.time()
    with torch.inference_mode():
        for k,it in enumerate(dumpset):
            w,sr=sf.read(it['path'],dtype='float32')
            if w.ndim>1: w=w.mean(1)
            x=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].to(dev)
            with torch.autocast('cuda',dtype=torch.bfloat16): lg=model(input_features=x).logits
            lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)
            if it['id'] in ref and len(agr)<50 and ref[it['id']].shape[0]==lp.shape[0]: agr.append(float((lp.argmax(-1)==ref[it['id']].argmax(-1)).mean()))
            out.append(dict(id=it['id'],group=it['g'],ref=it['ref'],dur=it['dur'],lp=lp))
    pickle.dump({'vocab':voc,'items':out},open(a.out+'/val_lp.pkl','wb'))
    log('FIN_DUMP clips',len(out),'accord argmax avec production %.2f%%'%(100*np.mean(agr) if agr else -1),'duree %.0fs'%(time.time()-td))
print('FIN_JOINT',a.mode,flush=True)
