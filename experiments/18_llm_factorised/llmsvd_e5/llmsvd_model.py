# Decodeur LLaMA d'omniASR LLM 300M v2 reimplante en PyTorch pur (sans fairseq2) : RMSNorm, attention causale 8 tetes avec RoPE
# entrelace (convention fairseq2), FFN GLU SiLU ; matrices pleines ou factorisees (rang r : x -> B(A x)). Trames de l'encodeur
# regroupees par stack puis projetees, deux vecteurs de prefixe (marqueur de langue, langue fon), BOS, texte, EOS.
import unicodedata
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
D=4096; H=8; HD=D//H
TONE_MARK={'1':'\u0301','2':'\u0300','3':'\u030c','4':'\u0302','5':'\u0304'}
VOWELS=set('aeiou\u025b\u0254\u0259')

def unit_text(u):
    # syllabe 'nɔ1' -> texte 'nɔ́' (ton place apres la voyelle, ou en fin pour une consonne syllabique)
    d=''
    while u and u[-1] in TONE_MARK: d=u[-1]+d; u=u[:-1]
    b=unicodedata.normalize('NFD',u); m=''.join(TONE_MARK[c] for c in d)
    if m:
        i=next((k for k,c in enumerate(b) if c in VOWELS),None)
        if i is None: b=b+m
        else:
            j=i+1
            while j<len(b) and unicodedata.combining(b[j]): j+=1
            b=b[:j]+m+b[j:]
    return unicodedata.normalize('NFC',b)

class LowRank(nn.Module):
    def __init__(s,i,o,r):
        super().__init__(); s.A=nn.Linear(i,r,bias=False); s.B=nn.Linear(r,o,bias=False)
    def forward(s,x): return s.B(s.A(x))

def lin(i,o,r): return nn.Linear(i,o,bias=False) if r<=0 else LowRank(i,o,r)

class RMS(nn.Module):
    def __init__(s,d,eps=1e-5):
        super().__init__(); s.weight=nn.Parameter(torch.ones(d)); s.eps=eps
    def forward(s,x):
        xf=x.float(); y=xf*torch.rsqrt(xf.pow(2).mean(-1,keepdim=True)+s.eps)
        return (y*s.weight.float()).to(x.dtype)

def rope_cs(pos):
    inv=1.0/(10000.0**(torch.arange(0,HD,2,device=pos.device,dtype=torch.float32)/HD))
    a=pos.float()[:,None]*inv[None]
    return a.cos(),a.sin()

def rope(x,cos,sin):
    xf=x.float().unflatten(-1,(HD//2,2)); x0=xf[...,0]; x1=xf[...,1]
    return torch.stack((x0*cos-x1*sin,x0*sin+x1*cos),-1).flatten(-2).to(x.dtype)

class Layer(nn.Module):
    def __init__(s,rdd,rdf,ff):
        super().__init__(); s.n1=RMS(D); s.n2=RMS(D)
        s.q=lin(D,D,rdd); s.k=lin(D,D,rdd); s.v=lin(D,D,rdd); s.o=lin(D,D,rdd)
        s.gate=lin(D,ff,rdf); s.inner=lin(D,ff,rdf); s.out=lin(ff,D,rdf)
    def forward(s,x,cos,sin,cache=None):
        B,T,_=x.shape; h=s.n1(x)
        q=rope(s.q(h).view(B,T,H,HD).transpose(1,2),cos,sin)
        k=rope(s.k(h).view(B,T,H,HD).transpose(1,2),cos,sin)
        v=s.v(h).view(B,T,H,HD).transpose(1,2)
        if cache is not None: k=torch.cat((cache[0],k),2); v=torch.cat((cache[1],v),2)
        o=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None and T>1)
        x=x+s.o(o.transpose(1,2).reshape(B,T,D))
        h=s.n2(x); x=x+s.out(F.silu(s.gate(h))*s.inner(h))
        return x,(k,v)

class LLMDec(nn.Module):
    def __init__(s,nlayers,rdd,rdf,nemb,nout,stack,ff=2816,enc_dim=1024):
        super().__init__(); s.stack=stack; s.enc_dim=enc_dim
        s.proj=nn.Linear(enc_dim*stack,D); s.prefix=nn.Parameter(torch.zeros(2,D))
        s.emb=nn.Embedding(nemb,D); s.layers=nn.ModuleList(Layer(rdd,rdf,ff) for _ in range(nlayers))
        s.norm=RMS(D); s.out=nn.Linear(D,nout,bias=False); s.ckpt=False
    def audio(s,h,n):
        res=[]
        for i,ni in enumerate(n):
            x=h[i,:int(ni)]; r=x.shape[0]%s.stack
            if r: x=torch.cat((x,x.new_zeros(s.stack-r,x.shape[1])))
            res.append(s.proj(x.reshape(-1,s.enc_dim*s.stack)))
        return res
    def run(s,x,cos,sin):
        for l in s.layers:
            if s.ckpt and s.training: x=checkpoint(lambda y,l=l: l(y,cos,sin)[0],x,use_reentrant=False)
            else: x=l(x,cos,sin)[0]
        return s.norm(x)
    def tf(s,h,n,toks,bos,eos):
        A=s.audio(h,n); dev=h.device; seqs=[]; spans=[]; tg=[]
        for a,t in zip(A,toks):
            e=s.emb(torch.tensor([bos]+list(t),device=dev))
            x=torch.cat((a.float(),s.prefix.float(),e.float())); st=a.shape[0]+2
            seqs.append(x); spans.append((st,len(t)+1)); tg+=list(t)+[eos]
        L=max(x.shape[0] for x in seqs)
        X=torch.zeros(len(seqs),L,D,device=dev)
        for i,x in enumerate(seqs): X[i,:x.shape[0]]=x
        cos,sin=rope_cs(torch.arange(L,device=dev))
        Y=s.run(X,cos,sin)
        Hs=torch.cat([Y[i,st:st+m] for i,(st,m) in enumerate(spans)])
        return s.out(Hs),torch.tensor(tg,device=dev)
    @torch.no_grad()
    def greedy(s,h,n,bos,eos,maxn,ban=()):
        a=s.audio(h,[n])[0]; dev=h.device
        x=torch.cat((a.float(),s.prefix.float(),s.emb(torch.tensor([bos],device=dev)).float()))[None]
        L=x.shape[1]; cos,sin=rope_cs(torch.arange(L,device=dev)); caches=[]
        for l in s.layers:
            x,c=l(x,cos,sin); caches.append(c)
        out=[]; pos=L
        while True:
            lg=s.out(s.norm(x[:,-1])).float()
            for b in ban: lg[:,b]=-float('inf')
            t=int(lg.argmax(-1))
            if t==eos or len(out)>=maxn: break
            out.append(t)
            x=s.emb(torch.tensor([[t]],device=dev)).float(); cos,sin=rope_cs(torch.tensor([pos],device=dev))
            for i,l in enumerate(s.layers): x,caches[i]=l(x,cos,sin,caches[i])
            pos+=1
        return out
