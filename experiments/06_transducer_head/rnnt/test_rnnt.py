# Tests unitaires de rnnt_lib (GPU) : perte RNN-T contre une recurrence directe, perte par enonce avec checkpoint contre
# perte en lot, double retropropagation, scores d'hypotheses (dont cible vide), masquage du sous-echantillonnage, glouton.
import sys, math, torch
import torchaudio.functional as AF
sys.path.insert(0,'/workspace/zindi/scripts')
from rnnt_lib import TransducerHead, rnnt_losses, score_hyps, greedy
torch.manual_seed(0); dev=torch.device('cuda')
OK=[True]
def chk(name,cond,info=''):
    print('TEST',name,'OK' if cond else 'ECHEC',info,flush=True)
    if not cond: OK[0]=False
def dp(lp,y):
    T,U1,V=lp.shape; al=torch.full((T,U1),-math.inf,dtype=torch.float64); al[0,0]=0.0
    for t in range(T):
        for u in range(U1):
            if t==0 and u==0: continue
            c=[]
            if t>0: c.append(al[t-1,u]+lp[t-1,u,0])
            if u>0: c.append(al[t,u-1]+lp[t,u-1,y[u-1]])
            al[t,u]=torch.logsumexp(torch.stack(c),0)
    return float(-(al[T-1,U1-1]+lp[T-1,U1-1,0]))
def i32(v): return torch.tensor(v,dtype=torch.int32,device=dev)
lg=torch.randn(1,7,5,9,device=dev); y=[3,1,8,2]
l=AF.rnnt_loss(lg,i32([y]),i32([7]),i32([4]),blank=0,reduction='sum')
r=dp(torch.log_softmax(lg[0].double().cpu(),-1),y)
chk('perte_vs_recurrence',abs(float(l)-r)<1e-3,(round(float(l),5),round(r,5)))
h=TransducerHead(V=36,enc_dim=64,d=32,pred=32,sub=2,drop=0.0).to(dev); h.eval()
H=torch.randn(3,21,64,device=dev); fl=torch.tensor([21,15,8],device=dev); seqs=[[5,6,7,8,9],[1,2],[30,31,32]]
with torch.no_grad():
    f,fl2=h.enc_proj(H,fl)
    fa,_=h.enc_proj(H[1:2,:15],fl[1:2]); fb,_=h.enc_proj(H[2:3,:8],fl[2:3])
chk('longueurs_sous_echantillonnees',fl2.tolist()==[11,8,4],fl2.tolist())
chk('masquage_remplissage',torch.allclose(f[1,:8],fa[0,:8],atol=1e-5) and torch.allclose(f[2,:4],fb[0,:4],atol=1e-5))
h.train()
def direct(f,fl2,seqs):
    B=len(seqs); U=max(len(q) for q in seqs); y=torch.zeros(B,U+1,dtype=torch.long,device=dev); tg=torch.zeros(B,U,dtype=torch.int32,device=dev)
    for b,q in enumerate(seqs): y[b,1:len(q)+1]=torch.tensor(q,device=dev); tg[b,:len(q)]=i32(q)
    g,_=h.pred_net(y); lg=h.joint(f[:,:,None,:],g[:,None,:,:])
    return AF.rnnt_loss(lg.float(),tg,fl2.int(),i32([len(q) for q in seqs]),blank=0,reduction='none')
H1=H.clone().requires_grad_(True); f1,l1=h.enc_proj(H1,fl); L1=rnnt_losses(h,f1,l1,seqs,amp=False); L1.sum().backward()
g1=H1.grad.clone(); p1=[p.grad.clone() for p in h.parameters()]; h.zero_grad(set_to_none=True)
H2=H.clone().requires_grad_(True); f2,l2=h.enc_proj(H2,fl); L2=direct(f2,l2,seqs); L2.sum().backward()
g2=H2.grad.clone(); p2=[p.grad.clone() for p in h.parameters()]; h.zero_grad(set_to_none=True)
chk('checkpoint_vs_lot_pertes',torch.allclose(L1,L2,atol=1e-3),([round(v,4) for v in L1.tolist()],[round(v,4) for v in L2.tolist()]))
chk('checkpoint_vs_lot_gradients',torch.allclose(g1,g2,atol=1e-4) and all(torch.allclose(x,z,atol=1e-4) for x,z in zip(p1,p2)))
H3=H.clone().requires_grad_(True); f3,l3=h.enc_proj(H3,fl); La=rnnt_losses(h,f3,l3,seqs,amp=True).sum(); Lb=(H3**2).sum()
ga=torch.autograd.grad(La,[H3],retain_graph=True)[0]; gb=torch.autograd.grad(La,[H3],retain_graph=True)[0]
(La+Lb).backward()
chk('double_retropropagation',torch.allclose(ga,gb,atol=1e-3) and torch.allclose(H3.grad,ga+2*H3.detach(),atol=1e-3))
h.zero_grad(set_to_none=True); h.eval()
with torch.no_grad():
    f0=f[0,:11]; Q=[seqs[0],[],[4],[7,7,7]]
    sc=score_hyps(h,f0,Q,amp=False); refs=[]
    for q in Q:
        yy=torch.zeros(1,len(q)+1,dtype=torch.long,device=dev)
        if q: yy[0,1:]=torch.tensor(q,device=dev)
        g,_=h.pred_net(yy); lgq=h.joint(f0[:,None,:],g[0][None,:,:])
        refs.append(-dp(torch.log_softmax(lgq.double().cpu(),-1),q))
    out=greedy(h,f0)
chk('scores_hypotheses',all(abs(x-z)<1e-3 for x,z in zip(sc,refs)),([round(v,4) for v in sc],[round(v,4) for v in refs]))
chk('glouton',isinstance(out,list) and all(0<k<36 for k in out) and len(out)<=3*11+10,len(out))
from rnnt_lib import rnnt_accum
h.train(); h.zero_grad(set_to_none=True)
H4=H.clone().requires_grad_(True); f4,l4=h.enc_proj(H4,fl); fd=f4.detach().requires_grad_(True)
ls=rnnt_accum(h,fd,l4,seqs,[0.3/(3*len(q)) for q in seqs],amp=False); (0.7*(H4**2).mean()+(f4*fd.grad).sum()).backward()
g4=H4.grad.clone(); p4=[p.grad.clone() for p in h.parameters()]; h.zero_grad(set_to_none=True)
H5=H.clone().requires_grad_(True); f5,l5=h.enc_proj(H5,fl); L5=direct(f5,l5,seqs)
(0.7*(H5**2).mean()+0.3*(L5/torch.tensor([len(q) for q in seqs],device=dev).float()).mean()).backward()
g5=H5.grad.clone(); p5=[p.grad.clone() for p in h.parameters()]; h.zero_grad(set_to_none=True)
chk('accumulation_vs_lot_pertes',all(abs(x-float(z))<1e-3 for x,z in zip(ls,L5)))
chk('accumulation_vs_lot_gradients',torch.allclose(g4,g5,atol=1e-5) and all(torch.allclose(x,z,atol=1e-5) for x,z in zip(p4,p5)))
print('FIN_TESTS','OK' if OK[0] else 'ECHEC',flush=True); sys.exit(0 if OK[0] else 1)
