# Affinage complet de openai/whisper-medium (encodeur-decodeur 769M) sur le fongbe tonal.
# Meme protocole que train_w2vbert.py / train_ctc_1b.py : DDP 2 GPU, AdamW8bit, plateau + arret anticipe,
# evaluation gloutonne avec la formule Zindi (general + 0,5 x religieux), memes donnees et meme validation.
# Encodeur a longueur variable (positions tronquees) : pas de remplissage a 30 s.
import os, sys, csv, json, time, random, argparse
import numpy as np
import torch, torch.nn.functional as F, torch.distributed as dist
import soundfile as sf
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
import bitsandbytes as bnb
import transformers.models.whisper.modeling_whisper as MW
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
from transformers.modeling_outputs import BaseModelOutput
S='/workspace/zindi'
sys.path.insert(0,S+'/official')
from syllabify import tonal_target
from score import measure

ap=argparse.ArgumentParser()
ap.add_argument('--out',required=True)
ap.add_argument('--steps',type=int,default=25000)
ap.add_argument('--enc-lr',type=float,default=5e-6)
ap.add_argument('--dec-lr',type=float,default=1e-5)
ap.add_argument('--warmup',type=int,default=500)
ap.add_argument('--max-sec',type=float,default=90)
ap.add_argument('--max-utt',type=float,default=30)
ap.add_argument('--eval-sec',type=float,default=240)
ap.add_argument('--eval-every',type=int,default=1000)
ap.add_argument('--eval-limit',type=int,default=0)
ap.add_argument('--val-books',default='JDG')
ap.add_argument('--ckpt-layers',action='store_true')
ap.add_argument('--seed',type=int,default=20261128)
ap.add_argument('--workers',type=int,default=6)
ap.add_argument('--log-every',type=int,default=100)
ap.add_argument('--init',default='')
ap.add_argument('--plateau',action='store_true')
ap.add_argument('--patience',type=int,default=2)
ap.add_argument('--decay-steps',type=int,default=4000)
ap.add_argument('--min-steps',type=int,default=0)
ap.add_argument('--dropout',type=float,default=0.1)
ap.add_argument('--mask-prob',type=float,default=0.05)
ap.add_argument('--mask-len',type=int,default=10)
ap.add_argument('--label-smooth',type=float,default=0.0)
ap.add_argument('--lang',default='yo')
ap.add_argument('--base',default=S+'/model/whisper-medium')
a=ap.parse_args()

dist.init_process_group('nccl'); rank=dist.get_rank(); world=dist.get_world_size()
torch.cuda.set_device(rank); dev=torch.device('cuda',rank)
torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
random.seed(a.seed+rank)
os.makedirs(a.out,exist_ok=True)
def log(*x):
    if rank==0: print(time.strftime('%H:%M:%S'),*x,flush=True)
log('args',vars(a))

# --- encodeur a longueur variable : meme calcul que l'original, positions tronquees a T ---
def enc_forward(self, input_features, attention_mask=None, **kw):
    x=F.gelu(self.conv1(input_features)); x=F.gelu(self.conv2(x)).permute(0,2,1)
    T=x.shape[1]
    if T>self.embed_positions.num_embeddings: raise ValueError('entree trop longue %d'%T)
    h=x+self.embed_positions.weight[:T]
    h=F.dropout(h,p=self.dropout,training=self.training)
    for layer in self.layers:
        if self.training and self.layerdrop>0 and torch.rand([])<self.layerdrop: continue
        h=layer(h,None)
    return BaseModelOutput(last_hidden_state=self.layer_norm(h))
MW.WhisperEncoder.forward=enc_forward

tok=WhisperTokenizer.from_pretrained(a.base,language=a.lang,task='transcribe',predict_timestamps=False)
EOT=tok.eos_token_id
PREFIX=tok('a').input_ids[:4]
log('prefixe',tok.convert_ids_to_tokens(PREFIX),'eot',EOT)

def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
def item(r):
    t=tonal_target(r['transcription'] or '')
    ids=tok(t).input_ids if t else []
    return {'path':S+'/data/'+r['audio_path'],'ids':ids,'dur':float(r['duration']),'ref':r['transcription'] or ''}
books=set(a.val_books.split(','))
rel=rows('Train_reliable'); bib=rows('Train_religious')
train=[item(r) for r in rel if r['recommended_validation']!='1']+[item(r) for r in bib if r['book'] not in books]
valg=[item(r) for r in rel if r['recommended_validation']=='1']
valr=[item(r) for r in bib if r['book'] in books]
n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and len(x['ids'])>5 and x['ids'][:4]==PREFIX and len(x['ids'])<=440]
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

FE=WhisperFeatureExtractor.from_pretrained(a.base)
def feats(path):
    w,sr=sf.read(path,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    assert sr==16000, sr
    x=FE(w,sampling_rate=16000,padding='longest',return_tensors='np',return_attention_mask=False)['input_features'][0]
    T=min(x.shape[1]//2*2,3000)
    return torch.from_numpy(np.ascontiguousarray(x[:,:T],dtype=np.float32)), len(w)
class DS(Dataset):
    def __init__(s,items): s.items=items
    def __len__(s): return len(s.items)
    def __getitem__(s,i):
        x,_=feats(s.items[i]['path']); return x,s.items[i]['ids'],i
def collate(b):
    T=max(x.shape[1] for x,_,_ in b); L=max(1,max(len(s) for _,s,_ in b)-1)
    X=torch.empty(len(b),80,T); FL=torch.zeros(len(b),dtype=torch.long)
    Din=torch.full((len(b),L),EOT,dtype=torch.long); Lab=torch.full((len(b),L),-100,dtype=torch.long)
    for j,(x,s,_) in enumerate(b):
        X[j]=x.max()-2.0  # niveau de silence de Whisper apres normalisation (max-8 en log10, puis /4)
        X[j,:,:x.shape[1]]=x; FL[j]=x.shape[1]
        n=len(s)-1
        if n>0:
            Din[j,:n]=torch.tensor(s[:-1]); Lab[j,:n]=torch.tensor(s[1:]); Lab[j,:3]=-100  # jetons de tache non appris
    return X,FL,Din,Lab,[x[2] for x in b]
def wi(_): torch.set_num_threads(1)

if rank==0:
    for it in train[:3]:
        x,n=feats(it['path']); log('controle trames',tuple(x.shape),'echantillons/160',n//160,'jetons',len(it['ids']))

def specaug(X,FL):
    if a.mask_prob<=0: return X
    for j in range(X.shape[0]):
        T=int(FL[j]); n=max(1,int(round(a.mask_prob*T/a.mask_len)))
        for _ in range(n):
            s=random.randint(0,max(0,T-a.mask_len)); X[j,:,s:s+a.mask_len]=0.0
    return X

torch.manual_seed(a.seed)
model=WhisperForConditionalGeneration.from_pretrained(a.base,dropout=a.dropout,attention_dropout=0.0,activation_dropout=0.0,
    encoder_layerdrop=0.0,decoder_layerdrop=0.0,apply_spec_augment=False,use_cache=False).float()
if a.init:
    model.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=False)['model']); log('init depuis',a.init)
if a.ckpt_layers: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
model.config.use_cache=False
model=model.to(dev)
V=model.config.vocab_size
ddp=DDP(model,device_ids=[rank],gradient_as_bucket_view=True); ddp.register_comm_hook(None,default_hooks.bf16_compress_hook)
eid={id(p) for p in model.model.encoder.parameters()}
enc=[p for p in model.parameters() if p.requires_grad and id(p) in eid]
dec=[p for p in model.parameters() if p.requires_grad and id(p) not in eid]
log('parametres entraines encodeur %.1fM decodeur %.1fM'%(sum(p.numel() for p in enc)/1e6,sum(p.numel() for p in dec)/1e6))
opt=bnb.optim.AdamW8bit([{'params':enc,'lr':0.0},{'params':dec,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)
DECAY=[None]
def sched(step):
    if a.plateau:
        if DECAY[0] is None and step>=a.steps-a.decay_steps: DECAY[0]=a.steps-a.decay_steps
        d=1.0 if DECAY[0] is None else max(0.05,1-(step-DECAY[0])/a.decay_steps)
    else:
        d=max(0.05,1-step/a.steps)
    w=min(1.0,(step+1)/a.warmup)*d
    return a.enc_lr*w,a.dec_lr*w

SUP=torch.zeros(V,dtype=torch.bool); SUP[EOT+1:]=True; SUP=SUP.to(dev)  # interdit jetons speciaux et horodatages
@torch.no_grad()
def greedy(X,maxdur):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        encout=BaseModelOutput(last_hidden_state=model.model.encoder(input_features=X).last_hidden_state)
        B=X.shape[0]; cur=torch.tensor(PREFIX,device=dev).repeat(B,1)
        done=torch.zeros(B,dtype=torch.bool,device=dev); past=None; outs=[]
        for _ in range(min(440,int(maxdur*20)+20)):
            o=model(encoder_outputs=encout,decoder_input_ids=cur,past_key_values=past,use_cache=True)
            past=o.past_key_values
            lg=o.logits[:,-1].float(); lg[:,SUP]=-float('inf')
            nx=torch.where(done,torch.full((B,),EOT,dtype=torch.long,device=dev),lg.argmax(-1))
            outs.append(nx); done|=nx==EOT; cur=nx[:,None]
            if bool(done.all()): break
    hyp=[];nofin=0
    for s in torch.stack(outs,1).tolist():
        if EOT in s: s=s[:s.index(EOT)]
        else: nofin+=1
        hyp.append(' '.join(tok.decode(s,skip_special_tokens=True).split()))
    return hyp,nofin
@torch.no_grad()
def evaluate(items):
    model.eval(); torch.cuda.empty_cache()
    order=sorted(range(len(items)),key=lambda i:items[i]['dur'])
    mine=batches_of(order,items,a.eval_sec)[rank::world]; res={}; nofin=0
    if mine:
        for X,FL,_,_,ix in DataLoader(DS(items),batch_sampler=mine,collate_fn=collate,num_workers=a.workers,worker_init_fn=wi):
            h,nf=greedy(X.to(dev,non_blocking=True),max(items[i]['dur'] for i in ix)); nofin+=nf
            for i,t in zip(ix,h): res[i]=t
    torch.cuda.empty_cache()
    allr=[None]*world; dist.all_gather_object(allr,(res,nofin)); model.train()
    merged={}; nf=0
    for r,n in allr: merged.update(r); nf+=n
    m=measure([(items[i]['ref'],merged.get(i,'')) for i in range(len(items))])
    out={k:round(float(m[k]),5) for k in ('score','TSER','TER_conditional') if k in m}; out['sans_fin']=nf
    return out

bad=0; STOP=False; step=0; epoch=0; best=1e9; t0=time.time(); hist=[]; audio=0.0; skipped=0; ntok=0
ds=DS(train); model.train()
while step<a.steps and not STOP:
    b=train_batches(train,a.max_sec,a.seed+epoch); nb=len(b)//world*world
    if epoch==0: log('batches par epoque',nb,'soit',nb//world,'pas')
    loader=DataLoader(ds,batch_sampler=b[rank:nb:world],collate_fn=collate,num_workers=a.workers,pin_memory=True,prefetch_factor=4,worker_init_fn=wi)
    for X,FL,Din,Lab,ix in loader:
        if step>=a.steps or STOP: break
        e,h=sched(step); opt.param_groups[0]['lr']=e; opt.param_groups[1]['lr']=h
        X=specaug(X.to(dev,non_blocking=True),FL); Lab=Lab.to(dev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            lg=ddp(input_features=X,decoder_input_ids=Din.to(dev),use_cache=False).logits
        loss=F.cross_entropy(lg.float().reshape(-1,V),Lab.reshape(-1),ignore_index=-100,label_smoothing=a.label_smooth)
        opt.zero_grad(set_to_none=True); loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if torch.isfinite(gn): opt.step()
        else: skipped+=1
        step+=1; audio+=float(FL.sum())*0.01; ntok+=int((Lab>=0).sum()); hist.append(loss.item())
        if step%a.log_every==0 or step in (1,5,10):
            el=time.time()-t0
            log('pas',step,'ep',epoch,'perte %.3f'%(sum(hist[-a.log_every:])/len(hist[-a.log_every:])),'gn %.2f'%float(gn),'lr_e %.2e lr_d %.2e'%(e,h),'%.2fs/pas'%(el/step),'audio %.1fh(x%d)'%(audio/3600,world),'jetons/pas %d'%(ntok/step),'mem %.1fGo'%(torch.cuda.max_memory_allocated(dev)/1e9),'saut',skipped)
        if step%a.eval_every==0 or step==a.steps:
            te=time.time(); g=evaluate(valg); r=evaluate(valr)
            log('EVAL pas',step,'general',g,'religieux',r,'duree %.0fs'%(time.time()-te))
            crit=g['score']+0.5*r['score']; improved=crit<best-1e-4
            if improved: best=crit; bad=0
            else: bad+=1
            if a.plateau and DECAY[0] is None and bad>=a.patience and step>=a.min_steps: DECAY[0]=step; log('stagnation',bad,'evaluations : decroissance du taux sur',a.decay_steps,'pas a partir du pas',step)
            if a.plateau and DECAY[0] is not None and step>=DECAY[0]+a.decay_steps: STOP=True; log('arret anticipe au pas',step)
            if rank==0:
                with open(a.out+'/metrics.jsonl','a') as f: f.write(json.dumps({'step':step,'general':g,'religious':r,'crit':crit,'time_s':time.time()-t0})+chr(10))
                if improved:
                    torch.save({'model':model.state_dict(),'config':model.config.to_dict(),'kind':'whisper-medium','prefix':PREFIX,'lang':a.lang,'step':step,'general':g,'religious':r,'args':vars(a)},a.out+'/best.pt'); log('meilleur sauvegarde',best)
            dist.barrier()
    epoch+=1
if rank==0: torch.save({'model':model.state_dict(),'config':model.config.to_dict(),'kind':'whisper-medium','prefix':PREFIX,'lang':a.lang,'step':step,'args':vars(a)},a.out+'/last.pt'); log('FIN meilleur',best)
dist.destroy_process_group()
