#!/usr/bin/env python
# Inference CPU frugale (1 thread) : w2v-BERT 2.0 CTC INT8 + KenLM (n-gramme mots, transcriptions de la competition).
# Usage : python infer_w2v.py --csv {csv} --root {root} --output {output} --weights system_w2v/
import os, ctypes
try:
    _libc=ctypes.CDLL('libc.so.6')
    _libc.mallopt(-8,1); _libc.mallopt(-3,262144); _libc.mallopt(-1,1048576)
    def _trim(): _libc.malloc_trim(0)
except OSError:
    def _trim(): pass
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(k,'1')
import sys, csv, json, math, argparse, unicodedata, wave, gc
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)
try: torch.set_num_interop_threads(1)
except RuntimeError: pass

def read_wav(p):
    with wave.open(p,'rb') as w:
        assert w.getsampwidth()==2 and w.getframerate()==16000
        x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768.0
        if w.getnchannels()>1: x=x.reshape(-1,w.getnchannels()).mean(1)
    return x

class PW(nn.Module):
    # Conv1d a noyau 1 ecrite comme Linear pour etre quantifiee.
    def __init__(s,i,o):
        super().__init__(); s.lin=nn.Linear(i,o,bias=False)
    def forward(s,x): return s.lin(x.transpose(1,2)).transpose(1,2)

def swap_pointwise(model):
    for mod in list(model.modules()):
        if type(mod).__name__=='Wav2Vec2BertConvolutionModule':
            for n in ('pointwise_conv1','pointwise_conv2'):
                c=getattr(mod,n); assert c.kernel_size[0]==1 and c.bias is None
                p=PW(c.in_channels,c.out_channels)
                if c.weight.device.type!='meta':
                    with torch.no_grad(): p.lin.weight.copy_(c.weight[:,:,0])
                setattr(mod,n,p)

def fast_attn_forward(self, hidden_states, attention_mask=None, relative_position_embeddings=None, output_attentions=False, **kw):
    # Meme calcul que Wav2Vec2BertSelfAttention (relative_key) sans le tenseur T x T x d des positions.
    assert self.position_embeddings_type in (None,'relative_key')
    B,T,_=hidden_states.shape; H=self.num_heads; D=self.head_size; sc=1.0/math.sqrt(D)
    q=self.linear_q(hidden_states).view(B,T,H,D).transpose(1,2)
    k=self.linear_k(hidden_states).view(B,T,H,D).transpose(1,2)
    v=self.linear_v(hidden_states).view(B,T,H,D).transpose(1,2)
    scores=torch.matmul(q,k.transpose(-2,-1))*sc
    if self.position_embeddings_type=='relative_key':
        L=self.left_max_position_embeddings; R=self.right_max_position_embeddings
        rel=torch.matmul(q,self.distance_embedding.weight.to(q.dtype).t())*sc
        pos=torch.arange(T,device=q.device)
        idx=(pos.view(1,-1)-pos.view(-1,1)).clamp(-L,R)+L
        scores.add_(torch.gather(rel,-1,idx.view(1,1,T,T).expand(B,H,T,T)))
        del rel, idx
    if attention_mask is not None: scores=scores+attention_mask
    probs=torch.softmax(scores,dim=-1); del scores
    out=torch.matmul(probs,v).transpose(1,2).reshape(B,T,H*D)
    return self.linear_out(out), None

def patch_attention():
    from transformers.models.wav2vec2_bert import modeling_wav2vec2_bert as MW
    MW.Wav2Vec2BertSelfAttention.forward=fast_attn_forward

def load_model(wdir):
    from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForCTC
    from torch.ao.nn.quantized.dynamic import Linear as QLinear
    patch_attention()
    cfg=Wav2Vec2BertConfig.from_json_file(os.path.join(wdir,'config.json'))
    with torch.device('meta'):
        m=Wav2Vec2BertForCTC(cfg); swap_pointwise(m)
    sd=torch.load(os.path.join(wdir,'model_int8.pt'),map_location='cpu',weights_only=False)
    q=sd['q']; f=sd['f']; del sd
    m.load_state_dict(f,strict=False,assign=True); del f
    for name in list(q.keys()):
        wq,b=q.pop(name)
        par,_,leaf=name.rpartition('.')
        ql=QLinear(wq.shape[1],wq.shape[0],bias_=b is not None,dtype=torch.qint8)
        ql.set_weight_bias(wq,b); del wq,b
        setattr(m.get_submodule(par),leaf,ql)
    bad=[n for n,p in list(m.named_parameters())+list(m.named_buffers()) if p.device.type=='meta']
    assert not bad, bad[:5]
    m.eval(); gc.collect(); _trim()
    return m

def features(fe,w):
    return fe(w,sampling_rate=16000,padding=False,return_tensors='pt',return_attention_mask=False)['input_features']

def logprobs(m,fe,w):
    lg=m(input_features=features(fe,w)).logits[0].float()
    return torch.log_softmax(lg,-1)

def greedy(lp,voc):
    prev=-1; s=[]
    for i in lp.argmax(-1).tolist():
        if i!=prev and i!=0: s.append(voc[i])
        prev=i
    return ''.join(s)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--weights',required=True); ap.add_argument('--chunk-sec',type=float,default=20.0)
    ap.add_argument('--no-lm',action='store_true')
    a=ap.parse_args()
    from transformers import SeamlessM4TFeatureExtractor
    voc=json.load(open(os.path.join(a.weights,'vocab.json'),encoding='utf-8'))
    dec=None; beam=32
    lmcfg=os.path.join(a.weights,'lm.json')
    if not a.no_lm and os.path.exists(lmcfg):
        c=json.load(open(lmcfg,encoding='utf-8')); beam=c.get('beam',32)
        from pyctcdecode import build_ctcdecoder
        uni=open(os.path.join(a.weights,c['unigrams']),encoding='utf-8').read().split()
        dec=build_ctcdecoder(['']+voc[1:],kenlm_model_path=os.path.join(a.weights,c['kenlm']),unigrams=uni,alpha=c['alpha'],beta=c['beta'])
        del uni
    fe=SeamlessM4TFeatureExtractor.from_pretrained(a.weights)
    m=load_model(a.weights)
    rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig')))
    out=open(a.output,'w',encoding='utf-8',newline=''); wr=csv.writer(out); wr.writerow(['id','transcription'])
    step=int(a.chunk_sec*16000)
    with torch.inference_mode():
        for r in rows:
            x=read_wav(os.path.join(a.root,r['audio_path'])); pieces=[]
            for s0 in range(0,max(len(x),1),step):
                seg=x[s0:s0+step]
                if len(seg)<800: continue
                lp=logprobs(m,fe,seg)
                pieces.append(dec.decode(lp.numpy(),beam_width=beam) if dec is not None else greedy(lp,voc))
            wr.writerow([r['id'],unicodedata.normalize('NFC',' '.join(' '.join(pieces).split()))])
            _trim()
    out.close()

if __name__=='__main__': main()
