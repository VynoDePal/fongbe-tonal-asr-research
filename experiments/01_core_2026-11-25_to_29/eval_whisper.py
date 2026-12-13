# Decodage de la validation avec un checkpoint Whisper affine : glouton (identique a l'entrainement) + faisceau N-best.
import os, sys, csv, json, time, argparse
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
from torch.utils.data import Dataset, DataLoader
import transformers.models.whisper.modeling_whisper as MW
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer, GenerationConfig
from transformers.generation.utils import GenerationMixin
from transformers.modeling_outputs import BaseModelOutput
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import measure
ap=argparse.ArgumentParser()
ap.add_argument('--ckpt',required=True)
ap.add_argument('--set',choices=['general','religious'],required=True)
ap.add_argument('--out',required=True)
ap.add_argument('--beams',type=int,default=8)
ap.add_argument('--eval-sec',type=float,default=120)
ap.add_argument('--max-clips',type=int,default=32)
ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--base',default=S+'/model/whisper-medium')
a=ap.parse_args()
dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=True
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
def enc_forward(self, input_features, attention_mask=None, **kw):
    x=F.gelu(self.conv1(input_features)); x=F.gelu(self.conv2(x)).permute(0,2,1)
    T=x.shape[1]; h=x+self.embed_positions.weight[:T]
    for layer in self.layers: h=layer(h,None)
    return BaseModelOutput(last_hidden_state=self.layer_norm(h))
MW.WhisperEncoder.forward=enc_forward
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False)
tok=WhisperTokenizer.from_pretrained(a.base,language=ck['lang'],task='transcribe',predict_timestamps=False)
PREFIX=list(ck['prefix']); EOT=tok.eos_token_id
model=WhisperForConditionalGeneration.from_pretrained(a.base).float(); model.load_state_dict(ck['model']); model.to(dev).eval()
model.config.use_cache=True; V=model.config.vocab_size
model.generation_config=GenerationConfig(decoder_start_token_id=PREFIX[0],bos_token_id=PREFIX[0],eos_token_id=EOT,pad_token_id=EOT)
log('checkpoint pas',ck['step'],'prefixe',tok.convert_ids_to_tokens(PREFIX))
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
if a.set=='general': src=[r for r in rows('Train_reliable') if r['recommended_validation']=='1']
else: src=[r for r in rows('Train_religious') if r['book']=='JDG']
items=[{'path':S+'/data/'+r['audio_path'],'dur':float(r['duration']),'ref':r['transcription'] or '','id':r.get('id','')} for r in src]
if a.limit: items=items[:a.limit]
log('clips',len(items))
FE=WhisperFeatureExtractor.from_pretrained(a.base)
class DS(Dataset):
    def __len__(s): return len(items)
    def __getitem__(s,i):
        w,sr=sf.read(items[i]['path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        x=FE(w,sampling_rate=16000,padding='longest',return_tensors='np',return_attention_mask=False)['input_features'][0]
        T=min(x.shape[1]//2*2,3000); return torch.from_numpy(np.ascontiguousarray(x[:,:T],dtype=np.float32)),i
def collate(b):
    T=max(x.shape[1] for x,_ in b); X=torch.empty(len(b),80,T)
    for j,(x,_) in enumerate(b): X[j]=x.max()-2.0; X[j,:,:x.shape[1]]=x
    return X,[i for _,i in b]
order=sorted(range(len(items)),key=lambda i:items[i]['dur']); bat=[];cur=[];mx=0.0
for i in order:
    d=items[i]['dur']
    if cur and (max(mx,d)*(len(cur)+1)>a.eval_sec or len(cur)>=a.max_clips): bat.append(cur);cur=[];mx=0.0
    cur.append(i);mx=max(mx,d)
if cur: bat.append(cur)
SUP=torch.zeros(V,dtype=torch.bool); SUP[EOT+1:]=True; SUP=SUP.to(dev); SUPL=list(range(EOT+1,V))
def clean(s):
    if EOT in s: s=s[:s.index(EOT)]
    return ' '.join(tok.decode(s,skip_special_tokens=True).split())
@torch.no_grad()
def run(X,maxdur):
    B=X.shape[0]; mxn=min(440,int(maxdur*20)+20)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        enc=BaseModelOutput(last_hidden_state=model.model.encoder(input_features=X).last_hidden_state)
        cur=torch.tensor(PREFIX,device=dev).repeat(B,1); done=torch.zeros(B,dtype=torch.bool,device=dev); past=None; outs=[]
        for _ in range(mxn):
            o=model(encoder_outputs=enc,decoder_input_ids=cur,past_key_values=past,use_cache=True); past=o.past_key_values
            lg=o.logits[:,-1].float(); lg[:,SUP]=-float('inf')
            nx=torch.where(done,torch.full((B,),EOT,dtype=torch.long,device=dev),lg.argmax(-1)); outs.append(nx); done|=nx==EOT; cur=nx[:,None]
            if bool(done.all()): break
        greedy=[clean(s) for s in torch.stack(outs,1).tolist()]
        gc=GenerationConfig(num_beams=a.beams,num_return_sequences=a.beams,do_sample=False,max_new_tokens=mxn,eos_token_id=EOT,pad_token_id=EOT,
            decoder_start_token_id=PREFIX[0],suppress_tokens=SUPL,use_cache=True,return_dict_in_generate=True,output_scores=True,length_penalty=1.0,early_stopping=True)
        o=GenerationMixin.generate(model,encoder_outputs=enc,decoder_input_ids=torch.tensor(PREFIX,device=dev).repeat(B,1),generation_config=gc)
    seq=o.sequences.view(B,a.beams,-1).tolist(); sc=o.sequences_scores.view(B,a.beams).float().tolist()
    beams=[[[clean(s[len(PREFIX):]),round(c,5)] for s,c in zip(seq[b],sc[b])] for b in range(B)]
    return greedy,beams
def safe_run(X,ix):
    try:
        return run(X.to(dev),max(items[i]['dur'] for i in ix))
    except torch.OutOfMemoryError:
        if len(ix)==1: raise
        torch.cuda.empty_cache(); h=len(ix)//2; log('manque memoire, lot divise',len(ix))
        g1,b1=safe_run(X[:h],ix[:h]); g2,b2=safe_run(X[h:],ix[h:]); return g1+g2,b1+b2
res={}; t0=time.time()
for k,(X,ix) in enumerate(DataLoader(DS(),batch_sampler=bat,collate_fn=collate,num_workers=4)):
    g,bm=safe_run(X,ix)
    for i,gg,bb in zip(ix,g,bm): res[i]=(gg,bb)
    if k%20==0: log('lot',k,'/',len(bat),'%.0fs'%(time.time()-t0))
audio=sum(x['dur'] for x in items); el=time.time()-t0
with open(a.out,'w') as f:
    for i in range(len(items)): f.write(json.dumps({'i':i,'id':items[i]['id'],'ref':items[i]['ref'],'greedy':res[i][0],'beams':res[i][1]},ensure_ascii=False)+chr(10))
def sc(pairs):
    m=measure(pairs); return {k:round(float(m[k]),5) for k in ('score','TSER','TER_conditional') if k in m}
refs=[x['ref'] for x in items]
orc=[]
for i in range(len(items)):
    hs=[h for h,_ in res[i][1]]+[res[i][0]]
    orc.append(min(hs,key=lambda h:float(measure([(refs[i],h)])['score'])))
out={'set':a.set,'n':len(items),'greedy':sc(list(zip(refs,[res[i][0] for i in range(len(items))]))),
     'beam_top1':sc(list(zip(refs,[res[i][1][0][0] for i in range(len(items))]))),'oracle':sc(list(zip(refs,orc))),
     'distinct_moy':round(float(np.mean([len(set(h for h,_ in res[i][1])) for i in range(len(items))])),2),'gpu_s':round(el,1),'audio_s':round(audio,1)}
print('RESULTAT',json.dumps(out),flush=True)
