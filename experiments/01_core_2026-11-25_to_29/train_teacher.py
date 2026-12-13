#!/usr/bin/env python
# Reglage du professeur omniASR_LLM_300M_v2 sur les seules donnees de la competition.
# Encodeur wav2vec2 entraine (FP32), decodeur LLaMA fige en BF16 + adaptateurs LoRA.
# Mono-GPU ou DDP (torchrun). --smoke N : N pas sur les lots les plus lourds, puis arret.
import os, sys, csv, json, math, time, random, wave, argparse, contextlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
S='/workspace/zindi'
NL=chr(10)
sys.path.insert(0,S+'/official')
from syllabify import tonal_target

ap=argparse.ArgumentParser()
ap.add_argument('--out',default=S+'/runs/teacher')
ap.add_argument('--max-sec',type=float,default=40.0)
ap.add_argument('--accum',type=int,default=2)
ap.add_argument('--max-steps',type=int,default=6000)
ap.add_argument('--warmup',type=int,default=400)
ap.add_argument('--lr-enc',type=float,default=3e-5)
ap.add_argument('--lr-lora',type=float,default=2e-4)
ap.add_argument('--rank',type=int,default=32)
ap.add_argument('--max-dur',type=float,default=20.0)
ap.add_argument('--eval-every',type=int,default=500)
ap.add_argument('--smoke',type=int,default=0)
ap.add_argument('--workers',type=int,default=6)
ap.add_argument('--resume',default='',help='checkpoint (encodeur + LoRA) a recharger')
ap.add_argument('--extra-ids',default='',help='ids Train_uncertain a ajouter (filtre B1U)')
A=ap.parse_args()

DDP=int(os.environ.get('WORLD_SIZE','1'))>1
if DDP:
    dist.init_process_group('nccl'); RANK=dist.get_rank(); WORLD=dist.get_world_size(); LOCAL=int(os.environ['LOCAL_RANK'])
else:
    RANK,WORLD,LOCAL=0,1,0
torch.cuda.set_device(LOCAL); dev=torch.device('cuda',LOCAL); MAIN=RANK==0
torch.manual_seed(1234)
def log(*a):
    if MAIN: print(time.strftime('%H:%M:%S'),*a,flush=True)

card_dir=os.path.expanduser('~/.config/fairseq2/assets'); os.makedirs(card_dir,exist_ok=True)
cp=card_dir+'/omni_local.yaml'
if MAIN and not os.path.exists(cp):
    open(cp,'w').write(NL.join(['name: omniASR_LLM_300M_v2_local','model_family: wav2vec2_llama','model_arch: 300m_v2','checkpoint: file:///workspace/zindi/model/omniASR-LLM-300M-v2.pt','tokenizer_ref: omniASR_tokenizer_written_v2'])+NL)
if DDP: dist.barrier()
from fairseq2.models.hub import load_model
from fairseq2.data.tokenizers.hub import load_tokenizer
try:
    from fairseq2.datasets import Seq2SeqBatch
except ImportError:
    from fairseq2.datasets.batch import Seq2SeqBatch

tok=load_tokenizer('omniASR_tokenizer_written_v2'); VI=tok.vocab_info; enc=tok.create_encoder()
PAD,BOS,EOS=VI.pad_idx,VI.bos_idx,VI.eos_idx
def encode(t):
    ids=enc(t).tolist()
    while ids and ids[0]==BOS: ids=ids[1:]
    while ids and ids[-1]==EOS: ids=ids[:-1]
    return ids
log('tokens bruts exemple', enc('un nɔ ɖu nu').tolist(), 'pad/bos/eos', PAD, BOS, EOS)

rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious')
def prep(r,g):
    t=' '.join(tonal_target(r['transcription'] or '').split())
    d=float(r['duration'])
    if not t or d<0.5: return None
    return dict(path=r['audio_path'],dur=d,ids=encode(t),g=g)
TR=[prep(r,'general') for r in rel if r['recommended_validation']!='1']+[prep(r,'religieux') for r in bib if r['book']!='JDG']
TR=[x for x in TR if x and x['dur']<=A.max_dur and x['ids']]
if A.extra_ids:
    keep=set(open(A.extra_ids).read().split())
    U=[prep(r,'uncertain') for r in rows('Train_uncertain') if r['id'] in keep]
    U=[x for x in U if x and x['dur']<=A.max_dur and x['ids']]
    log('incertain ajoute',len(U),'clips, %.1f h'%(sum(x['dur'] for x in U)/3600),'sur',len(keep),'ids')
    TR+=U
VA=[prep(r,'general') for r in rel if r['recommended_validation']=='1']+[prep(r,'religieux') for r in bib if r['book']=='JDG']
# Validation toujours filtree a 20 s : meme echantillon que la premiere serie, pertes comparables.
VA=[x for x in VA if x and x['dur']<=20.0 and x['ids']]
rg=random.Random(0)
VS={'general':rg.sample([x for x in VA if x['g']=='general'],200),'religieux':rg.sample([x for x in VA if x['g']=='religieux'],100)}
log('train',len(TR),'clips, %.1f h'%(sum(x['dur'] for x in TR)/3600),'| tokens moyens %.1f'%(sum(len(x['ids']) for x in TR)/len(TR)),'| val',sum(len(v) for v in VS.values()))

def pack(items,max_sec):
    items=sorted(items,key=lambda x:x['dur']); B=[]; cur=[]
    for x in items:
        if cur and (len(cur)+1)*x['dur']>max_sec: B.append(cur); cur=[]
        cur.append(x)
    if cur: B.append(cur)
    return B

def read(p):
    with wave.open(S+'/data/'+p,'rb') as w:
        sr=w.getframerate(); ch=w.getnchannels()
        x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
    assert sr==16000, sr
    if ch>1: x=x.reshape(-1,ch).mean(1)
    x=torch.from_numpy(x.copy()); return F.layer_norm(x,x.shape)

class DS(Dataset):
    def __init__(s,batches): s.b=batches
    def __len__(s): return len(s.b)
    def __getitem__(s,i):
        b=s.b[i]; w=[read(x['path']) for x in b]; L=[len(v) for v in w]
        W=torch.zeros(len(b),max(L))
        for j,v in enumerate(w): W[j,:len(v)]=v
        T=[x['ids'] for x in b]; TL=[len(t) for t in T]
        Tg=torch.full((len(b),max(TL)),PAD,dtype=torch.long)
        for j,t in enumerate(T): Tg[j,:len(t)]=torch.tensor(t)
        return W,L,Tg,TL

def mkbatch(W,L,Tg,TL):
    return Seq2SeqBatch(source_seqs=W.to(dev,non_blocking=True),source_seq_lens=[int(x) for x in L],
        target_seqs=Tg.to(dev,non_blocking=True),target_seq_lens=[int(x) for x in TL],example={'lang':['fon_Latn']*len(L)})

t0=time.time()
m=load_model('omniASR_LLM_300M_v2_local',device=dev,dtype=torch.float32)
for p in m.parameters(): p.requires_grad_(False)
# Convertir seulement les poids en BF16 : les tampons (frequences RoPE) restent en FP32.
for n in ('llama_decoder','text_frontend','final_proj'):
    for p in getattr(m,n).parameters(): p.data=p.data.to(torch.bfloat16)
for mod in (m.encoder,m.encoder_proj):
    for p in mod.parameters(): p.requires_grad_(True)

class AB(nn.Module):
    def __init__(s,i,o,r):
        super().__init__(); s.A=nn.Parameter(torch.randn(r,i)/math.sqrt(i)); s.B=nn.Parameter(torch.zeros(o,r)); s.drop=nn.Dropout(0.05)
SCALE=1.0
lora=nn.ModuleDict(); names=[]
for n,mod in m.llama_decoder.named_modules():
    w=getattr(mod,'weight',None); cn=type(mod).__name__.lower()
    if isinstance(w,torch.Tensor) and w.dim()==2 and 'embed' not in cn and 'norm' not in cn:
        k=n.replace('.','__'); lora[k]=AB(w.shape[1],w.shape[0],A.rank); names.append((k,type(mod).__name__))
        def hook(mod,inp,out,k=k):
            a=lora[k]; return out+F.linear(F.linear(a.drop(inp[0]),a.A),a.B)*SCALE
        mod.register_forward_hook(hook)
m.lora=lora.to(dev)
if A.resume:
    ck0=torch.load(A.resume,map_location='cpu',weights_only=False)
    miss,unexp=m.load_state_dict(ck0['state'],strict=False)
    assert not unexp, unexp[:5]
    want=set(ck0['state']); got=want-set(miss)
    assert got==want, len(want-got)
    log('reprise',A.resume,'pas',ck0.get('step'),'| tenseurs recharges',len(got))
    del ck0
enc_p=[p for mod in (m.encoder,m.encoder_proj) for p in mod.parameters()]
lora_p=list(lora.parameters())
log('chargement %.0f s'%(time.time()-t0),'| entrainables encodeur %.1fM lora %.1fM'%(sum(p.numel() for p in enc_p)/1e6,sum(p.numel() for p in lora_p)/1e6),
    '| modules lora',len(names),sorted(set(c for _,c in names)),[k for k,_ in names[:7]])
opt=torch.optim.AdamW([{'params':enc_p,'lr':A.lr_enc,'weight_decay':0.01},{'params':lora_p,'lr':A.lr_lora,'weight_decay':0.0}],betas=(0.9,0.98),eps=1e-8,fused=True)
BASE=[A.lr_enc,A.lr_lora]
def lr_at(s):
    if s<A.warmup: return (s+1)/A.warmup
    p=min(1.0,(s-A.warmup)/max(1,A.max_steps-A.warmup)); return 0.05+0.95*0.5*(1+math.cos(math.pi*p))
model=torch.nn.parallel.DistributedDataParallel(m,device_ids=[LOCAL],find_unused_parameters=True) if DDP else m

def val_loss(limit=None):
    m.eval(); res={}
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        for g,items in VS.items():
            tot=0.0; n=0
            for b in pack(items,A.max_sec)[:limit]:
                W,L,Tg,TL=DS([b])[0]
                l=float(m(mkbatch(W,L,Tg,TL)))/len(b); k=sum(TL)+len(b)
                tot+=l*k; n+=k
            res[g]=round(tot/n,4)
    m.train(); return res

step=0
def save(name):
    if not MAIN: return
    sd={k:v.detach().cpu() for k,v in m.state_dict().items() if k.startswith(('encoder.','encoder_proj.','lora.'))}
    torch.save({'state':sd,'args':vars(A),'step':step,'scale':SCALE,'lora_names':[k for k,_ in names]},A.out+'/'+name+'.tmp')
    os.replace(A.out+'/'+name+'.tmp',A.out+'/'+name)

os.makedirs(A.out,exist_ok=True)
ALL=pack(TR,A.max_sec)
log('micro-lots',len(ALL),'| pas par epoque %.0f'%(len(ALL)/WORLD/A.accum))
if A.smoke:
    worst=sorted(ALL,key=lambda b:-(len(b)*b[-1]['dur']*50+len(b)*max(len(x['ids']) for x in b)))[:A.smoke*A.accum]
best=1e9; hist=[]; ep=0; done=False; m.train()
while not done:
    if A.smoke: order=worst
    else:
        r=random.Random(100+ep); order=ALL[:]; r.shuffle(order); n=len(order)//WORLD; order=order[RANK::WORLD][:n]
    dl=DataLoader(DS(order),batch_size=None,shuffle=False,num_workers=A.workers,pin_memory=True,prefetch_factor=4)
    acc=0; tl=0.0; tt=time.time(); since=0
    for W,L,Tg,TL in dl:
        batch=mkbatch(W,L,Tg,TL)
        last=(acc==A.accum-1)
        ctx=model.no_sync() if (DDP and not last) else contextlib.nullcontext()
        with ctx:
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss=model(batch)/len(L)
            (loss/A.accum).backward()
        tl+=float(loss)/A.accum; acc+=1
        if acc<A.accum: continue
        acc=0
        f=lr_at(step)
        for g,b0 in zip(opt.param_groups,BASE): g['lr']=b0*f
        gn=torch.nn.utils.clip_grad_norm_(enc_p+lora_p,1.0)
        lg=sum(float(p.grad.norm())**2 for p in lora_p if p.grad is not None)**0.5
        opt.step(); opt.zero_grad(set_to_none=True); step+=1; since+=1
        if A.smoke or step%50==0:
            log(f'pas {step} ep {ep} perte {tl:.4f} gn {float(gn):.2f} lora_gn {lg:.4f} lr {f:.3f} {(time.time()-tt)/since:.2f} s/pas pic {torch.cuda.max_memory_allocated(dev)/1e9:.1f} Go')
            tt=time.time(); since=0
        tl=0.0
        if A.smoke and step>=A.smoke: done=True; break
        if step%A.eval_every==0 or step>=A.max_steps:
            if MAIN:
                v=val_loss(); s=v['general']+0.5*v['religieux']; hist.append([step,v]); log('VAL',step,v)
                save('last.pt')
                if s<best: best=s; save('best.pt')
                json.dump(hist,open(A.out+'/val_hist.json','w'))
            if DDP: dist.barrier()
            if step>=A.max_steps: done=True; break
    ep+=1
if A.smoke: log('val rapide',val_loss(limit=3))
log('FIN')
if DDP: dist.destroy_process_group()

