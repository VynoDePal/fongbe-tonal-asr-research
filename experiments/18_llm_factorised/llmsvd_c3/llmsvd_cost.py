# Cout CPU (1 thread, INT8 dynamique) d'omniASR LLM 300M v2 factorise par SVD. Encodeur wav2vec2 300M (config xls-r-300m),
# projection, decodeur LLaMA (dim 4096, 8 tetes, GLU 2816) dont chaque matrice m x n devient deux matrices de rang
# r = rho*m*n/(m+n) ; vocabulaire elague a V jetons. Poids nuls ou aleatoires : mesure de cout seulement (taille, RTF).
# Prefill des trames audio (regroupees par stack) + langue + BOS, puis generation jeton par jeton avec cache KV
# (nombre de jetons = transcription tokenisee + EOS). Usage : llmsvd_cost.py --configs rho:couches:stack,... --out f.jsonl
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,csv,io,time,json,math,argparse
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F,soundfile as sf
torch.set_num_threads(1)
from torch.ao.nn.quantized.dynamic import Linear as QL
ap=argparse.ArgumentParser()
ap.add_argument('--configs',required=True); ap.add_argument('--clips',type=int,default=16)
ap.add_argument('--vocab',type=int,default=140); ap.add_argument('--out',required=True)
a=ap.parse_args()
S='/workspace/zindi'
import sentencepiece as spm
sp=spm.SentencePieceProcessor(model_file=S+'/model/omniASR_tokenizer_written_v2.model')
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))[:a.clips]
D,H,FF=4096,8,2816; HD=D//H
inv=1.0/(10000.0**(torch.arange(0,HD,2).float()/HD)); fr=torch.outer(torch.arange(8192).float(),inv); COS,SIN=fr.cos(),fr.sin()
def rope(x,p0):
    T=x.shape[2]; c=COS[p0:p0+T]; s=SIN[p0:p0+T]; h=x.shape[-1]//2; x1=x[...,:h]; x2=x[...,h:]
    return torch.cat([x1*c-x2*s,x2*c+x1*s],-1)
def rms(x,w): return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+1e-5)*w
RANKS={}
def lin(i,o,rho):
    if rho>=1: return QL(i,o,bias_=False,dtype=torch.qint8)
    r=max(8,int(round(rho*i*o/(i+o)))); RANKS[(i,o)]=r
    return nn.Sequential(QL(i,r,bias_=False,dtype=torch.qint8),QL(r,o,bias_=False,dtype=torch.qint8))
class Layer(nn.Module):
    def __init__(s,rho):
        super().__init__(); s.n1=nn.Parameter(torch.ones(D)); s.n2=nn.Parameter(torch.ones(D))
        s.q=lin(D,D,rho); s.k=lin(D,D,rho); s.v=lin(D,D,rho); s.o=lin(D,D,rho)
        s.g=lin(D,FF,rho); s.i=lin(D,FF,rho); s.out=lin(FF,D,rho)
    def forward(s,x,cache,p0):
        B,T,_=x.shape; h=rms(x,s.n1)
        q=s.q(h).view(B,T,H,HD).transpose(1,2); k=s.k(h).view(B,T,H,HD).transpose(1,2); v=s.v(h).view(B,T,H,HD).transpose(1,2)
        q=rope(q,p0); k=rope(k,p0)
        if cache is not None: k=torch.cat([cache[0],k],2); v=torch.cat([cache[1],v],2)
        o=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None and T>1)
        x=x+s.o(o.transpose(1,2).reshape(B,T,D)); h=rms(x,s.n2)
        return x+s.out(F.silu(s.g(h))*s.i(h)),(k,v)
class Dec(nn.Module):
    def __init__(s,L,rho,stack,V):
        super().__init__(); s.stack=stack
        s.proj=QL(1024*stack,D,bias_=True,dtype=torch.qint8); s.emb=nn.Embedding(V+2,D); s.lang=nn.Parameter(torch.zeros(1,1,D))
        s.layers=nn.ModuleList(Layer(rho) for _ in range(L)); s.nf=nn.Parameter(torch.ones(D)); s.final=QL(D,V,bias_=False,dtype=torch.qint8)
    def run(s,x,caches,p0):
        new=[]
        for i,l in enumerate(s.layers):
            x,c=l(x,None if caches is None else caches[i],p0); new.append(c)
        return s.final(rms(x[:,-1:],s.nf)).argmax(-1),new
def sizeof(m):
    b=io.BytesIO(); torch.save(m.state_dict(),b); return b.tell()
from transformers import Wav2Vec2Model, Wav2Vec2Config
cfg=Wav2Vec2Config.from_pretrained(S+'/model/xls-r-300m'); cfg.mask_time_prob=0.0
torch.manual_seed(0); enc=Wav2Vec2Model(cfg).eval()
enc=torch.ao.quantization.quantize_dynamic(enc,{nn.Linear},dtype=torch.qint8,inplace=True); ENC_B=sizeof(enc)
FEATS=[]; audio=0.0; enc_t=0.0; ntok=0
with torch.inference_mode():
    for r in rows:
        w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
        if w.ndim>1: w=w.mean(1)
        n=len(sp.encode(r.get('transcription') or ''))+1; audio+=len(w)/16000; ntok+=n
        step=320000 if len(w)>480000 else len(w)
        for s0 in range(0,len(w),step):
            seg=torch.from_numpy(np.ascontiguousarray(w[s0:s0+step]))[None]
            if seg.shape[1]<800: continue
            seg=F.layer_norm(seg,seg.shape); t0=time.perf_counter(); f=enc(seg).last_hidden_state; enc_t+=time.perf_counter()-t0
            FEATS.append((f,max(1,round(n*seg.shape[1]/len(w)))))
print('ENCODEUR',json.dumps(dict(clips=len(rows),audio_s=round(audio,1),jetons=ntok,jetons_par_s=round(ntok/audio,2),enc_s=round(enc_t,1),rtf_enc=round(enc_t/audio,3),taille_enc_Mo=round(ENC_B/1e6,1))),flush=True)
out=open(a.out,'a')
for c in a.configs.split(','):
    rho,L,stack=c.split(':'); rho=float(rho); L=int(L); stack=int(stack); RANKS.clear()
    torch.manual_seed(0); dec=Dec(L,rho,stack,a.vocab).eval()
    nparam=sum((m.weight().numel() if isinstance(m,QL) else 0) for m in dec.modules())
    DEC_B=sizeof(dec); pre=0.0; gen=0.0
    with torch.inference_mode():
        for f,n in FEATS:
            T=f.shape[1]//stack*stack; g=f[:,:T].reshape(1,T//stack,1024*stack)
            t0=time.perf_counter()
            x=torch.cat([dec.proj(g),dec.lang,dec.emb(torch.tensor([[a.vocab]]))],1)
            tok,caches=dec.run(x,None,0); p=x.shape[1]; t1=time.perf_counter()
            for j in range(n):
                tok,caches=dec.run(dec.emb(torch.zeros(1,1,dtype=torch.long)),caches,p); p+=1
            t2=time.perf_counter(); pre+=t1-t0; gen+=t2-t1
    tot=(ENC_B+DEC_B)/1e6
    res=dict(rho=rho,couches=L,stack=stack,rangs={'%dx%d'%k:v for k,v in RANKS.items()},param_dec_M=round(nparam/1e6,1),taille_dec_Mo=round(DEC_B/1e6,1),
             taille_totale_Mo=round(tot,1),rtf_enc=round(enc_t/audio,3),rtf_prefill=round(pre/audio,3),rtf_generation=round(gen/audio,3),rtf_total=round((enc_t+pre+gen)/audio,3))
    print('CONFIG',json.dumps(res),flush=True); out.write(json.dumps(res)+chr(10)); out.flush(); del dec
print('FIN')
