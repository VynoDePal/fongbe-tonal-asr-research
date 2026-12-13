# Tete transducteur (RNN-T) legere au niveau caracteres pour l'encodeur w2v-BERT : sous-echantillonnage x2 des trames,
# reseau de prediction LSTM, reseau conjoint additif. Le blank (0) sert aussi de symbole de depart.
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio.functional as AF
from torch.utils.checkpoint import checkpoint

class TransducerHead(nn.Module):
    def __init__(s,V=36,enc_dim=1024,d=320,pred=320,sub=2,drop=0.1):
        super().__init__(); s.V=V; s.sub=sub; s.d=d; s.enc_dim=enc_dim; s.pred_dim=pred
        s.enc=nn.Linear(enc_dim*sub,d); s.emb=nn.Embedding(V,pred); s.lstm=nn.LSTM(pred,pred,1,batch_first=True)
        s.pred=nn.Linear(pred,d); s.out=nn.Linear(d,V); s.dp=nn.Dropout(drop)
    def cfg(s): return dict(V=s.V,enc_dim=s.enc_dim,d=s.d,pred=s.pred_dim,sub=s.sub)
    def enc_proj(s,H,flen):
        B,T,E=H.shape
        valid=torch.arange(T,device=H.device)[None,:]<flen[:,None]
        H=H.masked_fill(~valid[...,None],0.0)
        pad=(-T)%s.sub
        if pad: H=F.pad(H,(0,0,0,pad))
        return s.enc(s.dp(H.reshape(B,-1,E*s.sub))),(flen+s.sub-1)//s.sub
    def pred_net(s,y,state=None):
        g,st=s.lstm(s.dp(s.emb(y)),state); return s.pred(g),st
    def joint(s,f,g): return s.out(torch.tanh(f+g))

def _ac(t,amp): return torch.autocast('cuda',dtype=torch.bfloat16,enabled=bool(amp and t.is_cuda))

def rnnt_losses(head,f,fl2,seqs,amp=True,ckpt=True):
    # Perte RNN-T (somme sur les chemins) par enonce ; reseau conjoint recalcule a la retropropagation (checkpoint).
    dev=f.device; B=len(seqs); U=max(len(q) for q in seqs)
    y=torch.zeros(B,U+1,dtype=torch.long,device=dev)
    for b,q in enumerate(seqs):
        if q: y[b,1:len(q)+1]=torch.tensor(q,dtype=torch.long,device=dev)
    g,_=head.pred_net(y); out=[]
    for b,q in enumerate(seqs):
        T=int(fl2[b]); u=len(q)
        tg=torch.tensor([q],dtype=torch.int32,device=dev); lt=torch.tensor([T],dtype=torch.int32,device=dev); lu=torch.tensor([u],dtype=torch.int32,device=dev)
        def fn(fb,gb,tg=tg,lt=lt,lu=lu):
            with _ac(fb,amp): lg=head.joint(fb[:,:,None,:],gb[:,None,:,:])
            return AF.rnnt_loss(lg.float(),tg,lt,lu,blank=0,reduction='sum')
        fb=f[b:b+1,:T]; gb=g[b:b+1,:u+1]
        out.append(checkpoint(fn,fb,gb,use_reentrant=False) if ckpt else fn(fb,gb))
    return torch.stack(out)

@torch.no_grad()
def score_hyps(head,f,seqs,amp=True,chunk=4):
    # Log-probabilite RNN-T exacte de chaque hypothese (f : T x d).
    dev=f.device; T=f.shape[0]; res=[0.0]*len(seqs)
    nz=[j for j,q in enumerate(seqs) if q]
    for c in range(0,len(nz),chunk):
        idx=nz[c:c+chunk]; n=len(idx); U=max(len(seqs[j]) for j in idx)
        y=torch.zeros(n,U+1,dtype=torch.long,device=dev); tg=torch.zeros(n,U,dtype=torch.int32,device=dev)
        for k,j in enumerate(idx):
            q=torch.tensor(seqs[j],dtype=torch.long,device=dev); y[k,1:len(seqs[j])+1]=q; tg[k,:len(seqs[j])]=q.int()
        g,_=head.pred_net(y)
        with _ac(f,amp): lg=head.joint(f[None,:,None,:],g[:,None,:,:])
        l=AF.rnnt_loss(lg.float(),tg,torch.full((n,),T,dtype=torch.int32,device=dev),torch.tensor([len(seqs[j]) for j in idx],dtype=torch.int32,device=dev),blank=0,reduction='none')
        for k,j in enumerate(idx): res[j]=-float(l[k])
    if len(nz)<len(seqs):
        g0,_=head.pred_net(torch.zeros(1,1,dtype=torch.long,device=dev))
        with _ac(f,amp): lg=head.joint(f,g0[0,0])
        e=float(torch.log_softmax(lg.float(),-1)[:,0].sum())
        for j,q in enumerate(seqs):
            if not q: res[j]=e
    return res

@torch.no_grad()
def greedy(head,f,max_sym=5):
    dev=f.device; y=torch.zeros(1,1,dtype=torch.long,device=dev); g,st=head.pred_net(y); g=g[0,0]; out=[]; lim=3*f.shape[0]+10
    for t in range(f.shape[0]):
        for _ in range(max_sym):
            k=int(head.joint(f[t],g).argmax())
            if k==0: break
            out.append(k)
            if len(out)>=lim: return out
            y[0,0]=k; g,st=head.pred_net(y,st); g=g[0,0]
    return out

def rnnt_accum(head,fd,fl2,seqs,coefs,amp=True):
    # Perte RNN-T enonce par enonce avec retropropagation immediate : le gradient s'accumule dans fd.grad
    # (fd = sortie de enc_proj detachee) et dans les parametres de la tete ; aucun graphe conjoint conserve.
    dev=fd.device; out=[]
    for b,q in enumerate(seqs):
        T=int(fl2[b]); u=len(q)
        y=torch.zeros(1,u+1,dtype=torch.long,device=dev); y[0,1:]=torch.tensor(q,dtype=torch.long,device=dev)
        g,_=head.pred_net(y)
        with _ac(fd,amp): lg=head.joint(fd[b:b+1,:T,None,:],g[:,None,:,:])
        l=AF.rnnt_loss(lg.float(),torch.tensor([q],dtype=torch.int32,device=dev),torch.tensor([T],dtype=torch.int32,device=dev),torch.tensor([u],dtype=torch.int32,device=dev),blank=0,reduction='sum')
        (coefs[b]*l).backward(); out.append(float(l)); del lg,l,g
    return out
