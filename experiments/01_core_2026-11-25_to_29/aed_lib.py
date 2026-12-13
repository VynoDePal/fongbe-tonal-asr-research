# Mini-AED : decodeur Transformer pre-LN au niveau caracteres (36 symboles + <sos/eos>), avec (B) ou sans (A)
# cross-attention sur la sortie de l'encodeur W2V-BERT gele. Le blank (0) sert de remplissage des entrees.
import math, torch, torch.nn as nn, torch.nn.functional as F
SOS=36; V=37; PAD=0
class Attn(nn.Module):
    def __init__(s,d,h,drop):
        super().__init__(); s.h=h; s.drop=drop; s.q=nn.Linear(d,d); s.k=nn.Linear(d,d); s.v=nn.Linear(d,d); s.o=nn.Linear(d,d)
    def split(s,x):
        B,L,D=x.shape; return x.view(B,L,s.h,D//s.h).transpose(1,2)
    def kv(s,m): return s.split(s.k(m)),s.split(s.v(m))
    def forward(s,x,k,v,causal=False,mask=None):
        y=F.scaled_dot_product_attention(s.split(s.q(x)),k,v,attn_mask=mask,is_causal=causal,dropout_p=s.drop if s.training else 0.0)
        B,H,L,Dh=y.shape
        return s.o(y.transpose(1,2).reshape(B,L,H*Dh))
class Layer(nn.Module):
    def __init__(s,d,h,cross,drop):
        super().__init__(); s.cross=cross
        s.ln1=nn.LayerNorm(d); s.sa=Attn(d,h,drop); s.ln3=nn.LayerNorm(d); s.f1=nn.Linear(d,4*d); s.f2=nn.Linear(4*d,d); s.dp=nn.Dropout(drop)
        if cross: s.ln2=nn.LayerNorm(d); s.ca=Attn(d,h,drop)
    def forward(s,x,kv=None,mask=None):
        h=s.ln1(x); k,v=s.sa.kv(h); x=x+s.dp(s.sa(h,k,v,causal=True))
        if s.cross: x=x+s.dp(s.ca(s.ln2(x),kv[0],kv[1],mask=mask))
        return x+s.dp(s.f2(s.dp(F.relu(s.f1(s.ln3(x))))))
class MiniAED(nn.Module):
    def __init__(s,d=256,L=4,h=4,cross=True,enc_dim=1024,drop=0.1,maxlen=1024):
        super().__init__(); s.d=d; s.cross=cross
        if cross: s.mem=nn.Linear(enc_dim,d); s.mem_ln=nn.LayerNorm(d)
        s.emb=nn.Embedding(V,d); s.layers=nn.ModuleList([Layer(d,h,cross,drop) for _ in range(L)]); s.ln=nn.LayerNorm(d); s.out=nn.Linear(d,V); s.dp=nn.Dropout(drop)
        pos=torch.arange(maxlen)[:,None].float(); div=torch.exp(torch.arange(0,d,2).float()*(-math.log(10000.0)/d))
        pe=torch.zeros(maxlen,d); pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div)
        s.register_buffer('pe',pe,persistent=False)
    def cross_kv(s,enc):
        if not s.cross: return None
        m=s.mem_ln(s.mem(enc)); return [l.ca.kv(m) for l in s.layers]
    def forward(s,ys,kvs=None,mask=None):
        x=s.dp(s.emb(ys)*math.sqrt(s.d)+s.pe[:ys.shape[1]]); N=ys.shape[0]
        for i,l in enumerate(s.layers):
            kv=None
            if s.cross:
                k,v=kvs[i]
                if k.shape[0]!=N: k=k.expand(N,-1,-1,-1); v=v.expand(N,-1,-1,-1)
                kv=(k,v)
            x=l(x,kv,mask)
        return s.out(s.ln(x))
    def token_logprobs(s,yi,yo,kvs=None,mask=None):
        lp=torch.log_softmax(s(yi,kvs,mask).float(),-1); valid=yo>=0
        g=lp.gather(-1,yo.clamp(min=0)[...,None])[...,0]
        return g*valid, valid
def to_ids(t,sym2id): return [sym2id[c] for c in t if c in sym2id]
def pad_targets(seqs):
    L=max(len(q) for q in seqs)+1; N=len(seqs)
    yi=torch.full((N,L),PAD,dtype=torch.long); yo=torch.full((N,L),-100,dtype=torch.long)
    for j,q in enumerate(seqs):
        n=len(q); yi[j,0]=SOS
        if n: yi[j,1:n+1]=torch.tensor(q); yo[j,:n]=torch.tensor(q)
        yo[j,n]=SOS
    return yi,yo
def seq_scores(model,kvs,seqs,mask=None,device='cpu'):
    yi,yo=pad_targets(seqs); g,v=model.token_logprobs(yi.to(device),yo.to(device),kvs,mask)
    return g.sum(1),v.sum(1)
def load_dec(path,map_location='cpu'):
    ck=torch.load(path,map_location=map_location,weights_only=False); m=MiniAED(**ck['cfg']); m.load_state_dict(ck['model'])
    return m.eval(),ck
