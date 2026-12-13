# Decodage glouton du LLM factorise a cache KV preallouee (aucun torch.cat par jeton) et liberation memoire (malloc_trim).
# Meme calcul que LLMDec.greedy de llmsvd_model.py.
import ctypes, torch, torch.nn.functional as F
import llmsvd_model as LM
try:
    _LIBC=ctypes.CDLL('libc.so.6')
except OSError:
    _LIBC=None
def trim():
    if _LIBC is not None: _LIBC.malloc_trim(0)
def _layer(l,x,cos,sin,p0,Kb,Vb):
    B,T,_=x.shape; h=l.n1(x)
    q=LM.rope(l.q(h).view(B,T,LM.H,LM.HD).transpose(1,2),cos,sin)
    k=LM.rope(l.k(h).view(B,T,LM.H,LM.HD).transpose(1,2),cos,sin)
    v=l.v(h).view(B,T,LM.H,LM.HD).transpose(1,2)
    Kb[:,:,p0:p0+T]=k; Vb[:,:,p0:p0+T]=v
    o=F.scaled_dot_product_attention(q,Kb[:,:,:p0+T],Vb[:,:,:p0+T],is_causal=T>1)
    x=x+l.o(o.transpose(1,2).reshape(B,T,LM.D))
    h=l.n2(x); return x+l.out(F.silu(l.gate(h))*l.inner(h))
@torch.inference_mode()
def greedy(dec,h,n,bos,eos,maxn,ban=()):
    a=dec.audio(h,[n])[0]
    x=torch.cat((a.float(),dec.prefix.float(),dec.emb(torch.tensor([bos])).float()))[None]
    L=x.shape[1]; cap=L+maxn+1
    COS,SIN=LM.rope_cs(torch.arange(cap))
    KB=[torch.empty(1,LM.H,cap,LM.HD) for _ in dec.layers]; VB=[torch.empty(1,LM.H,cap,LM.HD) for _ in dec.layers]
    for i,l in enumerate(dec.layers): x=_layer(l,x,COS[:L],SIN[:L],0,KB[i],VB[i])
    out=[]; pos=L
    while True:
        lg=dec.out(dec.norm(x[:,-1])).float()
        for b in ban: lg[:,b]=-float('inf')
        t=int(lg.argmax(-1))
        if t==eos or len(out)>=maxn: break
        out.append(t)
        x=dec.emb(torch.tensor([[t]])).float()
        for i,l in enumerate(dec.layers): x=_layer(l,x,COS[pos:pos+1],SIN[pos:pos+1],pos,KB[i],VB[i])
        pos+=1
    return out
