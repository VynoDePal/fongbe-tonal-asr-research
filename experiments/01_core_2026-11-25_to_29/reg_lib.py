# Pertes OTC au niveau du token (Kumar et al. 2026, arXiv:2609.30160, graphe OTC-T) et CR-CTC (Yao et al. 2024, arXiv:2410.05101), PyTorch pur.
# Graphe OTC-T compose avec la topologie CTC : par etat de transcription k : B_k (blank, 4k) et S_k (boucle joker, 4k+1) ;
# par token k : L_k (token, 4k-2) et P_k (contournement joker, 4k-1). Emission du joker = moyenne des posteriors non-blank.
# Poids : entrer dans P_k coute w_byp, entrer dans S_k coute w_self (une fois par arc, pas par trame). Joker -> joker interdit sans blank.
import math, numpy as np, torch, torch.nn.functional as F
NEG=-1e9
def build_graph(targets,V,device,dtype=torch.float32):
    B=len(targets); N=4*max([len(y) for y in targets]+[0])+2; D=5
    src=np.zeros((B,N,D),np.int64); kind=np.full((B,N,D),3,np.int64)
    emit=np.zeros((B,N),np.int64); valid=np.zeros((B,N),bool); final=np.zeros((B,N),bool)
    ikind=np.full((B,N),3,np.int64); tokid=np.full((B,N),-1,np.int64); stype=np.full((B,N),-1,np.int64)
    for b,y in enumerate(targets):
        U=len(y)
        def put(n,e,st,tk,lst):
            valid[b,n]=True; emit[b,n]=e; stype[b,n]=st; tokid[b,n]=tk
            for d,(s,kd) in enumerate(lst): src[b,n,d]=s; kind[b,n,d]=kd
        for k in range(U+1):
            lst=[(4*k,0),(4*k+1,0)]
            if k>=1: lst+=[(4*k-2,0),(4*k-1,0)]
            put(4*k,0,0,-1,lst)
            lst=[(4*k+1,0),(4*k,2)]
            if k>=1: lst.append((4*k-2,2))
            put(4*k+1,V,1,-1,lst)
        for k in range(1,U+1):
            j=k-1
            lst=[(4*k-2,0),(4*j,0),(4*j+1,0)]
            if j>=1:
                lst.append((4*j-1,0))
                if y[j-1]!=y[k-1]: lst.append((4*j-2,0))
            put(4*k-2,y[k-1],2,y[k-1],lst)
            lst=[(4*k-1,0),(4*j,1)]
            if j>=1: lst.append((4*j-2,1))
            put(4*k-1,V,3,y[k-1],lst)
        ikind[b,0]=0; ikind[b,1]=2
        if U>=1: ikind[b,2]=0; ikind[b,3]=1
        final[b,4*U]=True; final[b,4*U+1]=True
        if U>=1: final[b,4*U-2]=True; final[b,4*U-1]=True
    t=lambda x,dt=None: torch.as_tensor(x,device=device,dtype=dt)
    return dict(N=N,src=t(src),kind=t(kind),emit=t(emit),valid=t(valid),final=t(final),ikind=t(ikind),
                entry=t(((kind==1)|(kind==2)).astype(np.float64),dtype),ientry=t(((ikind==1)|(ikind==2)).astype(np.float64),dtype),
                tokid=t(tokid),stype=t(stype))
def otc_logz(lp,fl,G,w_byp,w_self,occ=None):
    # lp : (T,B,V) log-probas ; renvoie log Z par enonce. occ : biais nul (B,N) dont le gradient donne le nombre attendu d entrees par etat.
    T,B,V=lp.shape; N=G['N']; D=G['src'].shape[-1]
    star=torch.logsumexp(lp[:,:,1:],-1,keepdim=True)-math.log(V-1)
    lpx=torch.cat([lp,star],-1)
    em=lpx.gather(2,G['emit'].unsqueeze(0).expand(T,B,N)).masked_fill(~G['valid'].unsqueeze(0),NEG)
    wt=lp.new_tensor([0.0,float(w_byp),float(w_self),NEG])
    inw=wt[G['kind']]; iw=wt[G['ikind']]
    if occ is not None:
        inw=inw+occ.unsqueeze(-1)*G['entry']; iw=iw+occ*G['ientry']
    alpha=iw+em[0]
    srcf=G['src'].reshape(B,N*D)
    act=torch.arange(T,device=lp.device).unsqueeze(1)<fl.to(lp.device).unsqueeze(0)
    for t in range(1,T):
        cand=alpha.gather(1,srcf).view(B,N,D)+inw
        alpha=torch.where(act[t].unsqueeze(1),torch.logsumexp(cand,-1)+em[t],alpha)
    return torch.logsumexp(alpha.masked_fill(~G['final'],NEG),-1)
def otc_occupancy(lp,fl,G,w_byp,w_self):
    occ=torch.zeros(lp.shape[1],G['N'],dtype=lp.dtype,device=lp.device,requires_grad=True)
    logz=otc_logz(lp,fl,G,w_byp,w_self,occ)
    g=torch.autograd.grad(logz.sum(),occ,retain_graph=True)[0]
    return logz,g
def cr_loss(lg_a,lg_b,mask):
    # 1/2 somme_t [KL(sg(p_b)||p_a) + KL(sg(p_a)||p_b)] sur les trames valides (Yao et al., eq. 4)
    up=lambda x: x if x.dtype==torch.float64 else x.float()
    la=F.log_softmax(up(lg_a),-1); lb=F.log_softmax(up(lg_b),-1)
    ta=la.detach(); tb=lb.detach()
    kab=(tb.exp()*(tb-la)).sum(-1); kba=(ta.exp()*(ta-lb)).sum(-1)
    return 0.5*((kab+kba)*mask.to(la.dtype)).sum()
def nonblank_entropy(lp,mask):
    # entropie non-blank ponderee par la masse non-blank (Kumar et al., eq. 3-4), lp : (B,T,V)
    p=lp.exp(); pb=p[...,0]; om=(1-pb).clamp_min(1e-12); q=p[...,1:]/om.unsqueeze(-1)
    H=-(q*torch.log(q.clamp_min(1e-30))).sum(-1); m=mask.to(p.dtype)
    return dict(wH=float((om*H*m).sum()),w=float((om*m).sum()),pb=float((pb*m).sum()),pmax=float((p.max(-1).values*m).sum()),n=float(m.sum()),logV=math.log(lp.shape[-1]-1))
