# Whisper medium affine en teacher forcing sous condition acoustique controlee (aucune generation, aucun entrainement) :
#   perm    : encodeur alimente par l'audio d'un AUTRE clip (derangement fixe) -> entree acoustique non informative
#   silence : encodeur alimente par du silence de meme duree -> a priori linguistique du decodeur
# Memes hypotheses, meme prefixe, meme tokenizer et meme encodeur a longueur variable que wnb_whisper_score.py.
import os, sys, csv, json, time, pickle, argparse, random, collections
import numpy as np, torch, torch.nn.functional as F, soundfile as sf
import transformers.models.whisper.modeling_whisper as MW
from transformers import WhisperForConditionalGeneration, WhisperFeatureExtractor, WhisperTokenizer
from transformers.modeling_outputs import BaseModelOutput
S='/workspace/zindi'
ap=argparse.ArgumentParser()
ap.add_argument('--nb',required=True); ap.add_argument('--out',required=True); ap.add_argument('--cond',choices=['perm','silence'],required=True)
ap.add_argument('--ckpt',default=S+'/runs/whisper/best.pt'); ap.add_argument('--whdir',default=S+'/runs/whisper')
ap.add_argument('--chunk',type=int,default=16); ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--base',default=S+'/model/whisper-medium')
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
PREFIX=list(ck['prefix']); EOT=tok.eos_token_id; step=ck['step']
assert tok('a').input_ids[:4]==PREFIX
model=WhisperForConditionalGeneration.from_pretrained(a.base).float(); model.load_state_dict(ck['model']); del ck
model.to(dev).eval()
log('condition',a.cond,'checkpoint pas',step)
FE=WhisperFeatureExtractor.from_pretrained(a.base)
PATH={}
for f in ('Train_reliable','Train_religious'):
    for r in csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')): PATH[r['id']]=S+'/data/'+r['audio_path']
WJ={}
for f in ('val_general.jsonl','val_religious.jsonl'):
    for l in open(os.path.join(a.whdir,f),encoding='utf-8'):
        r=json.loads(l); WJ[r['id']]=(r['greedy'],[b[0] for b in r['beams']])
NB=pickle.load(open(a.nb,'rb'))['items']; n=len(NB); src=list(range(n))
if a.cond=='perm':
    rg=random.Random(a.seed); sh=list(range(n)); rg.shuffle(sh)
    for i in range(n): src[sh[i]]=sh[(i+1)%n]
    assert all(src[i]!=i for i in range(n))
def load(p):
    w,sr=sf.read(p,dtype='float32')
    if w.ndim>1: w=w.mean(1)
    assert sr==16000
    return w
st=collections.Counter(); out={}; t0=time.time(); audio=0.0
for k,x in enumerate(NB):
    g,wb=WJ[x['id']]
    texts=list(dict.fromkeys([h['text'] for h in x['hyps']]+wb+[g]))
    w=load(PATH[x['id']])
    if a.cond=='silence': w=np.zeros_like(w)
    else: w=load(PATH[NB[src[k]]['id']])
    feat=FE(w,sampling_rate=16000,padding='longest',return_tensors='np',return_attention_mask=False)['input_features'][0]
    T=min(feat.shape[1]//2*2,3000); X=torch.from_numpy(np.ascontiguousarray(feat[:,:T],dtype=np.float32))[None].to(dev)
    audio+=len(w)/16000; res={}
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        E=model.model.encoder(input_features=X).last_hidden_state
        for c in range(0,len(texts),a.chunk):
            ch=texts[c:c+a.chunk]; ids=[tok(t).input_ids if t else PREFIX+[EOT] for t in ch]
            st['textes']+=len(ch)
            L=max(len(s) for s in ids)-1
            Din=torch.full((len(ch),L),EOT,dtype=torch.long); Lab=torch.full((len(ch),L),-100,dtype=torch.long)
            for j,s in enumerate(ids):
                Din[j,:len(s)-1]=torch.tensor(s[:-1]); Lab[j,:len(s)-1]=torch.tensor(s[1:]); Lab[j,:3]=-100
            lg=model(encoder_outputs=BaseModelOutput(last_hidden_state=E.expand(len(ch),-1,-1)),decoder_input_ids=Din.to(dev),use_cache=False).logits
            lp=torch.log_softmax(lg.float(),-1)
            gl=lp.gather(-1,Lab.to(dev).clamp(min=0)[...,None])[...,0].cpu().numpy()
            for j,s in enumerate(ids):
                res[ch[j]]=(np.array(s[4:],dtype=np.int32),gl[j,3:len(s)-1].astype(np.float32))
    out[x['id']]=res
    if k%200==0: log('clip',k,'/',n,'%.0fs'%(time.time()-t0))
el=time.time()-t0
stats=dict(st); stats.update(condition=a.cond,clips=n,checkpoint_pas=step,duree_gpu_s=round(el,1),audio_s=round(audio,1))
pickle.dump({'stats':stats,'scores':out},open(a.out,'wb'))
print('FIN_WSCORE',json.dumps(stats),flush=True)
