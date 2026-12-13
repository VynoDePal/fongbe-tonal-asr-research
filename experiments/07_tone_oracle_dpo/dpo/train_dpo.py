# DPO tonal sur avg70 (runs/w2vavg70/best.pt lu sans modification). Paires : y+ = reference tonale, y- = variante tonale (memes lettres)
# du N-best sans modele de langue que le CTC prefere ou presque. Degel des N dernieres couches et de la tete CTC ; modele en mode evaluation
# (sans dropout ni masquage), pour que la reference avg70 precalculee corresponde au pas 0.
#   D : -logsigmoid(beta*[(logp+ - ref+) - (logp- - ref-)]) + ctc_w*CTC(y+)
#   C : controle, ctc_w*CTC(y+) seul, memes clips et memes lots.
# Suivi : CTC glouton sur les 1000 clips de reglage, classement des paires de validation (reglage / test) et d'un echantillon fixe de paires d'entrainement.
import os,sys,csv,json,time,random,argparse,math,pickle
import numpy as np,torch,torch.nn.functional as F,soundfile as sf
from torch.utils.data import Dataset,DataLoader
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import measure
from transformers import Wav2Vec2BertForCTC,Wav2Vec2BertConfig,SeamlessM4TFeatureExtractor
ap=argparse.ArgumentParser()
ap.add_argument('--mode',choices=['D','C'],required=True); ap.add_argument('--out',required=True)
ap.add_argument('--pairs',default=S+'/diag_dpo/pairs_train.pkl'); ap.add_argument('--val-pairs',default=S+'/diag_dpo/pairs_val.pkl')
ap.add_argument('--steps',type=int,default=2000); ap.add_argument('--unfreeze',type=int,default=4)
ap.add_argument('--enc-lr',type=float,default=1e-6); ap.add_argument('--head-lr',type=float,default=2e-6)
ap.add_argument('--warmup',type=int,default=100); ap.add_argument('--decay-from',type=int,default=1000)
ap.add_argument('--beta',type=float,default=0.5); ap.add_argument('--ctc-w',type=float,default=1.0)
ap.add_argument('--max-sec',type=float,default=90); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--eval-steps',default='0,250,500,750,1000,1250,1500,1750,2000'); ap.add_argument('--ckpt-steps',default='1000,2000')
ap.add_argument('--log-every',type=int,default=50); ap.add_argument('--seed',type=int,default=20261202); ap.add_argument('--workers',type=int,default=6)
ap.add_argument('--init',default=S+'/runs/w2vavg70/best.pt'); ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl')
ap.add_argument('--eval-limit',type=int,default=0); ap.add_argument('--train-sample',type=int,default=1000); ap.add_argument('--dump-limit',type=int,default=0)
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
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious'); INFO={r['id']:r for r in rel+bib}
def attach(xs):
    for x in xs:
        r=INFO[x['id']]; x['path']=S+'/data/'+r['audio_path']; x['dur']=float(r['duration'])
    return xs
P=pickle.load(open(a.pairs,'rb')); assert P['vocab']==voc, 'vocabulaire paires'
train=[x for x in attach(P['pairs']) if x['dur']<=a.max_utt]; del P
VP=pickle.load(open(a.val_pairs,'rb')); assert VP['vocab']==voc, 'vocabulaire paires validation'
vpairs=attach(VP['pairs']); del VP
TID={x['id'] for x in pickle.load(open(a.tune_from,'rb'))['items']}
for x in vpairs: x['tune']=x['id'] in TID
def vitem(r,g): return dict(id=r['id'],g=g,path=S+'/data/'+r['audio_path'],dur=float(r['duration']),ref=r['transcription'] or '')
val=[vitem(r,'general') for r in rel if r['recommended_validation']=='1']+[vitem(r,'religieux') for r in bib if r['book']=='JDG']
tune=[x for x in val if x['id'] in TID]
if a.eval_limit:
    tune=random.Random(0).sample(tune,min(a.eval_limit,len(tune))); vpairs=random.Random(0).sample(vpairs,min(a.eval_limit,len(vpairs)))
trs=random.Random(2).sample(train,min(a.train_sample,len(train)))
dumpset=val if not a.dump_limit else val[:a.dump_limit//2]+val[-(a.dump_limit-a.dump_limit//2):]
log('paires entrainement',len(train),'difficiles',sum(x['hard'] for x in train),'heures %.1f'%(sum(x['dur'] for x in train)/3600),'paires validation',len(vpairs),'reglage',len(tune),'echantillon',len(trs),'dump',len(dumpset))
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
    def __getitem__(s,i): return feats(s.items[i]['path']),i
def collate(b):
    L=torch.tensor([x[0].shape[0] for x in b]); T=int(L.max())
    X=torch.zeros(len(b),T,b[0][0].shape[1]); M=torch.zeros(len(b),T,dtype=torch.long)
    for j,x in enumerate(b): X[j,:x[0].shape[0]]=x[0]; M[j,:x[0].shape[0]]=1
    return X,M,[x[1] for x in b]
def wi(_): torch.set_num_threads(1)
cfg=Wav2Vec2BertConfig.from_dict(ck['config']); model=Wav2Vec2BertForCTC(cfg); model.load_state_dict(ck['model'])
log('init',a.init,'moyenne',ck.get('avg')); del ck
model.to(dev); model.eval()
for p in model.parameters(): p.requires_grad_(False)
LAYERS=model.wav2vec2_bert.encoder.layers; NL=len(LAYERS); TL=list(range(NL-a.unfreeze,NL)); TLS=set(TL)
for i in TL:
    for p in LAYERS[i].parameters(): p.requires_grad_(True)
for p in model.lm_head.parameters(): p.requires_grad_(True)
EP=[p for i in TL for p in LAYERS[i].parameters()]; HP=list(model.lm_head.parameters())
log('couches degelees',TL,'encodeur %.1fM tete %d'%(sum(p.numel() for p in EP)/1e6,sum(p.numel() for p in HP)))
opt=torch.optim.AdamW([{'params':EP,'lr':0.0,'base':a.enc_lr},{'params':HP,'lr':0.0,'base':a.head_lr}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
def lrf(step):
    f=min(1.0,(step+1)/a.warmup)
    if a.decay_from and step>=a.decay_from: f*=max(0.05,1-(step-a.decay_from)/max(1,a.steps-a.decay_from))
    return f
def fwd(X,M,grad):
    ctx=torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast('cuda',dtype=torch.bfloat16):
        H=model.wav2vec2_bert(input_features=X.to(dev,non_blocking=True),attention_mask=M.to(dev)).last_hidden_state
        lg=model.lm_head(H)
    return lg.float()
def seq_logp(lg,fl,seqs):
    lp=F.log_softmax(lg,-1).transpose(0,1)
    T=torch.cat([torch.tensor(s,dtype=torch.long) for s in seqs]).to(dev); L=torch.tensor([len(s) for s in seqs],device=dev)
    nll=F.ctc_loss(lp,T,fl,L,blank=0,reduction='none',zero_infinity=True)
    return -nll,L,nll>0
def ctc_text(am):
    s=[];prev=-1
    for t in am.tolist():
        if t!=prev and t!=0: s.append(voc[t])
        prev=t
    return ' '.join(''.join(s).split())
@torch.no_grad()
def pair_eval(items):
    order=sorted(range(len(items)),key=lambda i:items[i]['dur']); bat=batches_of(order,items,a.eval_sec)
    m=np.zeros(len(items)); dp=np.zeros(len(items)); okv=np.zeros(len(items),bool)
    for X,M,ix in DataLoader(DS(items),batch_sampler=bat,collate_fn=collate,num_workers=min(a.workers,4),worker_init_fn=wi):
        lg=fwd(X,M,False); fl=M.sum(1).to(dev)
        lpp,_,o1=seq_logp(lg,fl,[items[i]['pos'] for i in ix]); lpn,_,o2=seq_logp(lg,fl,[items[i]['neg'] for i in ix])
        for b,i in enumerate(ix): m[i]=float(lpp[b]-lpn[b]); dp[i]=float(lpp[b])-items[i]['ref_pos']; okv[i]=bool(o1[b] and o2[b])
    return m,dp,okv
def pstats(items,m,dp,okv,sel=None):
    sel=(np.ones(len(items),bool) if sel is None else sel)&okv
    if not sel.any(): return dict(n=0)
    hd=np.array([x['hard'] for x in items])&sel
    return dict(n=int(sel.sum()),acc=round(float((m[sel]>0).mean()),4),acc_difficiles=round(float((m[hd]>0).mean()),4) if hd.any() else None,n_difficiles=int(hd.sum()),
        marge_moy=round(float(m[sel].mean()),4),derive_logp_pos=round(float(dp[sel].mean()),4))
@torch.no_grad()
def evaluate():
    order=sorted(range(len(tune)),key=lambda i:tune[i]['dur']); bat=batches_of(order,tune,a.eval_sec); hyp={}
    for X,M,ix in DataLoader(DS(tune),batch_sampler=bat,collate_fn=collate,num_workers=min(a.workers,4),worker_init_fn=wi):
        lg=fwd(X,M,False); am=lg.argmax(-1).cpu(); fl=M.sum(1)
        for b,i in enumerate(ix): hyp[i]=ctc_text(am[b,:int(fl[b])])
    o={}
    for gname in ('general','religieux'):
        idx=[i for i in range(len(tune)) if tune[i]['g']==gname]
        if idx: o['ctc_'+gname]=round(float(measure([(tune[i]['ref'],hyp[i]) for i in idx])['score']),5)
    o['ctc_composite']=round(o.get('ctc_general',0)+0.5*o.get('ctc_religieux',0),5)
    m,dp,okv=pair_eval(vpairs); tu=np.array([x['tune'] for x in vpairs])
    o['paires_val_reglage']=pstats(vpairs,m,dp,okv,tu); o['paires_val_test']=pstats(vpairs,m,dp,okv,~tu)
    m2,dp2,ok2=pair_eval(trs); o['paires_train_echantillon']=pstats(trs,m2,dp2,ok2)
    return o
def save(step):
    torch.save(dict(model=model.state_dict(),config=model.config.to_dict(),vocab=voc,kind='w2v-bert-2.0',step=step,mode=a.mode,args=vars(a)),a.out+'/ckpt_%d.pt'%step)
    log('checkpoint',step)
if 0 in EVS:
    te=time.time(); ev=evaluate(); log('EVAL pas 0',json.dumps(ev),'duree %.0fs'%(time.time()-te)); jl(dict(type='eval',step=0,**ev))
ds=DS(train); step=0; epoch=0; t0=time.time(); win=[]; skipped=0
while step<a.steps:
    b=train_batches(train,a.max_sec,a.seed+epoch)
    if epoch==0: log('lots par epoque',len(b),'premier lot',b[0][:4])
    loader=DataLoader(ds,batch_sampler=b,collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for X,M,ix in loader:
        if step>=a.steps: break
        fr=lrf(step)
        for gp in opt.param_groups: gp['lr']=gp['base']*fr
        it=[train[i] for i in ix]
        lg=fwd(X,M,True); fl=M.sum(1).to(dev)
        lpp,Lp,o1=seq_logp(lg,fl,[x['pos'] for x in it]); lpn,_,o2=seq_logp(lg,fl,[x['neg'] for x in it])
        ok=o1&o2
        if not bool(ok.any()): skipped+=1; continue
        refp=torch.tensor([x['ref_pos'] for x in it],device=dev,dtype=torch.float32); refn=torch.tensor([x['ref_neg'] for x in it],device=dev,dtype=torch.float32)
        ctc=(-lpp[ok]/Lp[ok].float()).mean()
        z=a.beta*((lpp-refp)-(lpn-refn))
        dpo=-F.logsigmoid(z[ok]).mean()
        loss=dpo+a.ctc_w*ctc if a.mode=='D' else a.ctc_w*ctc
        opt.zero_grad(set_to_none=True); loss.backward()
        if step==0:
            fz=list(model.wav2vec2_bert.feature_projection.parameters())+[p for i in range(NL) if i not in TLS for p in LAYERS[i].parameters()]
            assert all(p.grad is None for p in fz), 'couches gelees avec gradient'
            log('controle gel OK')
        gn=float(torch.nn.utils.clip_grad_norm_(EP+HP,1.0))
        lv=float(loss.detach())
        if math.isfinite(gn) and math.isfinite(lv): opt.step()
        else: skipped+=1
        step+=1
        with torch.no_grad():
            win.append((float(dpo),float(ctc),float((lpp[ok]>lpn[ok]).float().mean()),float((z[ok]/a.beta).mean()),float((lpp[ok]-refp[ok]).abs().mean()),gn,int(ok.sum())))
        if step==1: log('controle reference pas 1 : ecart moyen |logp+ - ref+|',round(win[-1][4],4),'lot',win[-1][6])
        if step%a.log_every==0 or step in (1,10):
            w=win[-a.log_every:]; sp=(time.time()-t0)/step
            d=dict(type='train',step=step,dpo=round(float(np.mean([x[0] for x in w])),5),ctc=round(float(np.mean([x[1] for x in w])),5),acc_lot=round(float(np.mean([x[2] for x in w])),4),
                recompense_implicite=round(float(np.mean([x[3] for x in w])),4),gn=round(float(np.mean([x[5] for x in w])),4),lr_f=round(fr,4),s_par_pas=round(sp,3),saut=skipped,mem_go=round(torch.cuda.max_memory_allocated(dev)/1e9,2))
            jl(d); log('pas',step,json.dumps(d))
        if step in EVS:
            te=time.time(); ev=evaluate(); log('EVAL pas',step,json.dumps(ev),'duree %.0fs'%(time.time()-te)); jl(dict(type='eval',step=step,**ev))
        if step in CKS: save(step)
    epoch+=1
log('FIN_TRAIN pas',step,'duree %.0fs'%(time.time()-t0),'sauts',skipped)
model.eval(); out=[]; td=time.time()
with torch.inference_mode():
    for k,it in enumerate(dumpset):
        w,sr=sf.read(it['path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        x=FE(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features'].to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16): lg=model(input_features=x).logits
        out.append(dict(id=it['id'],group=it['g'],ref=it['ref'],dur=it['dur'],lp=F.log_softmax(lg[0].float(),-1).cpu().numpy().astype(np.float16)))
        if k%500==0: log('dump',k,len(dumpset),'%.0fs'%(time.time()-td))
pickle.dump({'vocab':voc,'items':out},open(a.out+'/val_lp.pkl','wb'))
log('FIN_DUMP clips',len(out),'duree %.0fs'%(time.time()-td))
print('FIN_DPO',a.mode,flush=True)
