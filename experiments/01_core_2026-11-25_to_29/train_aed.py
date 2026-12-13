# Smoke test Mini-AED : decodeur 4x256 entraine en cross-entropy sur les 138 h de W2V-BERT.
#   B : cross-attention sur l'encodeur W2V-BERT (runs/w2v/best.pt) gele, calcule a la volee en BF16.
#   A : meme decodeur sans cross-attention (controle textuel), memes lots dans le meme ordre.
# Evaluation sur les 1 000 clips de reglage seulement (perte, precision par jeton, B avec memoire permutee).
import os, sys, csv, json, time, random, argparse, hashlib, pickle, unicodedata, math
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
from torch.utils.data import Dataset, DataLoader
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from syllabify import tonal_target
from aed_lib import MiniAED, SOS, V, PAD, pad_targets, to_ids
ap=argparse.ArgumentParser()
ap.add_argument('--mode',choices=['A','B'],required=True); ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=1500); ap.add_argument('--lr',type=float,default=1e-3); ap.add_argument('--warmup',type=int,default=200)
ap.add_argument('--max-sec',type=float,default=180); ap.add_argument('--max-utt',type=float,default=30); ap.add_argument('--eval-sec',type=float,default=240)
ap.add_argument('--eval-every',type=int,default=250); ap.add_argument('--ckpt-steps',default='500,1000,1500'); ap.add_argument('--log-every',type=int,default=50)
ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--workers',type=int,default=8)
ap.add_argument('--enc-mask',type=float,default=0.05); ap.add_argument('--label-smooth',type=float,default=0.1); ap.add_argument('--drop',type=float,default=0.1)
ap.add_argument('--d',type=int,default=256); ap.add_argument('--layers',type=int,default=4); ap.add_argument('--heads',type=int,default=4)
ap.add_argument('--enc',default=S+'/runs/w2v/best.pt'); ap.add_argument('--tune-nb',default=S+'/diag_wnb/nb_1000.pkl'); ap.add_argument('--eval-limit',type=int,default=0)
a=ap.parse_args()
dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out,exist_ok=True); CK={int(x) for x in a.ckpt_steps.split(',') if x}
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
def jl(d):
    with open(a.out+'/metrics.jsonl','a') as f: f.write(json.dumps(d)+chr(10))
log('args',vars(a))
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']; sym2id={s:i for i,s in enumerate(voc)}
TONE=torch.tensor([i for i,s in enumerate(voc) if len(s)==1 and unicodedata.combining(s)],dtype=torch.long,device=dev)
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
def item(r,g=''):
    return {'id':r['id'],'g':g,'path':S+'/data/'+r['audio_path'],'ids':to_ids(tonal_target(r['transcription'] or ''),sym2id),'dur':float(r['duration'])}
def nframes(n): return (1+(n-400)//160)//2 if n>=400 else 0
def feasible(it):
    ids=it['ids']; rep=sum(1 for i in range(1,len(ids)) if ids[i]==ids[i-1])
    return len(ids)>0 and nframes(int(it['dur']*16000))>=len(ids)+rep
rel=rows('Train_reliable'); bib=rows('Train_religious')
train=[item(r) for r in rel if r['recommended_validation']!='1']+[item(r) for r in bib if r['book']!='JDG']
n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]
tids={x['id'] for x in pickle.load(open(a.tune_nb,'rb'))['items']}
val=[item(r,'general') for r in rel if r['recommended_validation']=='1' and r['id'] in tids]+[item(r,'religieux') for r in bib if r['book']=='JDG' and r['id'] in tids]
if a.eval_limit: rg=random.Random(0); val=rg.sample(val,min(a.eval_limit,len(val)))
log('train',len(train),'/',n0,'heures %.1f'%(sum(x['dur'] for x in train)/3600),'reglage',len(val),'symboles_ton',TONE.tolist())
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
FE=None
if a.mode=='B':
    from transformers import SeamlessM4TFeatureExtractor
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
    def __getitem__(s,i):
        it=s.items[i]; return (feats(it['path']) if a.mode=='B' else None),it['ids'],i
def collate(b):
    yi,yo=pad_targets([x[1] for x in b]); ix=[x[2] for x in b]
    if a.mode=='A': return None,None,yi,yo,ix
    T=max(x[0].shape[0] for x in b); X=torch.zeros(len(b),T,b[0][0].shape[1]); M=torch.zeros(len(b),T,dtype=torch.long)
    for j,x in enumerate(b): X[j,:x[0].shape[0]]=x[0]; M[j,:x[0].shape[0]]=1
    return X,M,yi,yo,ix
def wi(_): torch.set_num_threads(1)
enc=None
if a.mode=='B':
    from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertConfig
    ck=torch.load(a.enc,map_location='cpu',weights_only=False); cfg=Wav2Vec2BertConfig.from_dict(ck['config'])
    full=Wav2Vec2BertForCTC(cfg); full.load_state_dict(ck['model'])
    log('encodeur gele',a.enc,'pas',ck.get('step'),'apply_spec_augment',cfg.apply_spec_augment,'mask_time_prob',cfg.mask_time_prob); del ck
    enc=full.wav2vec2_bert; del full; enc.to(dev).eval()
    for p in enc.parameters(): p.requires_grad_(False)
    assert cfg.apply_spec_augment or a.enc_mask==0
def time_mask(M):
    if a.enc_mask<=0: return None
    B,T=M.shape; mk=torch.zeros(B,T,dtype=torch.bool)
    for j in range(B):
        n=int(M[j].sum()); k=max(1,int(round(a.enc_mask*n/10)))
        for _ in range(k): s0=random.randint(0,max(0,n-10)); mk[j,s0:min(n,s0+10)]=True
    return mk
def encode(X,M,mi=None):
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        kw=dict(input_features=X.to(dev,non_blocking=True),attention_mask=M.to(dev))
        if mi is not None: kw['mask_time_indices']=mi.to(dev)
        H=enc(**kw).last_hidden_state
    return H.float()
CFG=dict(d=a.d,L=a.layers,h=a.heads,cross=a.mode=='B',drop=a.drop)
dec=MiniAED(**CFG).to(dev)
CA=[p for n,p in dec.named_parameters() if '.ca.' in n or n.startswith('mem')]
log('decodeur',a.mode,'parametres',sum(p.numel() for p in dec.parameters()),'dont cross-attention et projection',sum(p.numel() for p in CA))
opt=torch.optim.AdamW(dec.parameters(),lr=a.lr,betas=(0.9,0.98),eps=1e-9,weight_decay=0.01)
def lr_at(step): return a.lr*min(1.0,(step+1)/a.warmup)
@torch.no_grad()
def evaluate():
    dec.eval(); order=sorted(range(len(val)),key=lambda i:val[i]['dur']); bat=batches_of(order,val,a.eval_sec)
    st={k:0.0 for k in ('nll','tok','cor','ttok','tcor','nllp','tokp','corp','tcorp','ttokp','nll_g','tok_g','nll_r','tok_r')}
    for X,M,yi,yo,ix in DataLoader(DS(val),batch_sampler=bat,collate_fn=collate,num_workers=min(a.workers,4),worker_init_fn=wi):
        yi=yi.to(dev); yo=yo.to(dev); kvs=None; mask=None; v=yo>=0; tm=v&torch.isin(yo,TONE)
        if a.mode=='B': H=encode(X,M); Mb=M.to(dev).bool(); kvs=dec.cross_kv(H); mask=Mb[:,None,None,:]
        lg=dec(yi,kvs,mask).float(); g=torch.log_softmax(lg,-1).gather(-1,yo.clamp(min=0)[...,None])[...,0]; pr=lg.argmax(-1)
        st['nll']-=float(g[v].sum()); st['tok']+=int(v.sum()); st['cor']+=int((pr==yo)[v].sum()); st['ttok']+=int(tm.sum()); st['tcor']+=int((pr==yo)[tm].sum())
        gm=torch.tensor([val[i]['g']=='general' for i in ix],device=dev)[:,None]
        st['nll_g']-=float(g[v&gm].sum()); st['tok_g']+=int((v&gm).sum()); st['nll_r']-=float(g[v&~gm].sum()); st['tok_r']+=int((v&~gm).sum())
        if a.mode=='B' and len(ix)>1:
            lp2=dec(yi,dec.cross_kv(H.roll(1,0)),Mb.roll(1,0)[:,None,None,:]).float(); g2=torch.log_softmax(lp2,-1).gather(-1,yo.clamp(min=0)[...,None])[...,0]; p2=lp2.argmax(-1)
            st['nllp']-=float(g2[v].sum()); st['tokp']+=int(v.sum()); st['corp']+=int((p2==yo)[v].sum()); st['ttokp']+=int(tm.sum()); st['tcorp']+=int((p2==yo)[tm].sum())
    dec.train()
    o=dict(nll=st['nll']/st['tok'],acc=st['cor']/st['tok'],acc_ton=st['tcor']/max(1,st['ttok']),nll_general=st['nll_g']/max(1,st['tok_g']),nll_religieux=st['nll_r']/max(1,st['tok_r']),jetons=int(st['tok']))
    if st['tokp']: o.update(nll_memoire_permutee=st['nllp']/st['tokp'],acc_memoire_permutee=st['corp']/st['tokp'],acc_ton_memoire_permutee=st['tcorp']/max(1,st['ttokp']))
    return {k:(round(v,5) if isinstance(v,float) else v) for k,v in o.items()}
ev=evaluate(); log('EVAL pas 0',json.dumps(ev)); jl(dict(type='eval',step=0,**ev))
ds=DS(train); step=0; epoch=0; t0=time.time(); win=[]; skipped=0; dec.train()
while step<a.steps:
    b=train_batches(train,a.max_sec,a.seed+epoch)
    if epoch==0: log('lots par epoque',len(b),'empreinte des lots',hashlib.md5(json.dumps(b[:300]).encode()).hexdigest())
    loader=DataLoader(ds,batch_sampler=b,collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4 if a.workers>0 else None,worker_init_fn=wi)
    for X,M,yi,yo,ix in loader:
        if step>=a.steps: break
        lr=lr_at(step)
        for gp in opt.param_groups: gp['lr']=lr
        yi=yi.to(dev,non_blocking=True); yo=yo.to(dev,non_blocking=True); kvs=None; mask=None
        if a.mode=='B': H=encode(X,M,time_mask(M)); kvs=dec.cross_kv(H); mask=M.to(dev).bool()[:,None,None,:]
        lg=dec(yi,kvs,mask).float()
        loss=F.cross_entropy(lg.reshape(-1,V),yo.reshape(-1),ignore_index=-100,label_smoothing=a.label_smooth)
        opt.zero_grad(set_to_none=True); loss.backward()
        if step==0 and enc is not None: assert all(p.grad is None for p in enc.parameters()), 'encodeur non gele'
        gca=float(torch.norm(torch.stack([p.grad.norm() for p in CA if p.grad is not None]))) if CA else 0.0
        gn=float(torch.nn.utils.clip_grad_norm_(dec.parameters(),1.0))
        if math.isfinite(gn): opt.step()
        else: skipped+=1
        v=yo>=0; win.append((float(loss),int(((lg.argmax(-1)==yo)&v).sum()),int(v.sum()),gn,gca)); step+=1
        if step%a.log_every==0 or step in (1,10):
            w=win[-a.log_every:]; tl=sum(x[0] for x in w)/len(w); ta=sum(x[1] for x in w)/max(1,sum(x[2] for x in w))
            gm=float(np.mean([x[3] for x in w])); gcm=float(np.mean([x[4] for x in w])); sp=(time.time()-t0)/step
            log('pas',step,'ep',epoch,'perte %.4f'%tl,'acc %.4f'%ta,'gn %.3f'%gm,'gn_cross %.3f'%gcm,'lr %.2e'%lr,'%.2fs/pas'%sp,'jetons/pas %d'%(sum(x[2] for x in w)/len(w)),'mem %.1fGo'%(torch.cuda.max_memory_allocated(dev)/1e9),'saut',skipped)
            jl(dict(type='train',step=step,loss=round(tl,5),acc=round(ta,5),gn=round(gm,4),gn_cross=round(gcm,4),lr=lr,s_par_pas=round(sp,3),saut=skipped))
        if step%a.eval_every==0 or step==a.steps:
            te=time.time(); ev=evaluate(); log('EVAL pas',step,json.dumps(ev),'duree %.0fs'%(time.time()-te)); jl(dict(type='eval',step=step,**ev))
        if step in CK:
            torch.save(dict(model=dec.state_dict(),cfg=CFG,step=step,mode=a.mode,args=vars(a)),a.out+'/ckpt_%d.pt'%step); log('checkpoint',step)
    epoch+=1
log('FIN pas',step,'duree %.0fs'%(time.time()-t0))
