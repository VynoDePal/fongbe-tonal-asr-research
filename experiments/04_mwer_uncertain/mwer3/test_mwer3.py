# Tests de mwer_fused : equivalence avec mwer_lib.mwer_loss sans offset, invariance a un decalage par clip,
# limite d'un offset dominant, gradients finis et non nuls, gradient numerique.
import sys,torch,numpy as np
sys.path.insert(0,'/workspace/zindi/scripts')
import mwer_lib as ML, mwer3_lib as L3
torch.manual_seed(0); T,B,V=60,3,36
lg=torch.randn(T,B,V,dtype=torch.float64,requires_grad=True); fl=torch.tensor([60,50,40])
rng=np.random.default_rng(0)
def rh(n): return tuple(int(x) for x in rng.integers(1,V,n))
G3=[];G=[]
for b in range(B):
    hyps=[rh(int(rng.integers(3,10))) for _ in range(5)]; errs=rng.random(5); w=1.0+b
    G3.append((b,hyps,errs,np.zeros(5),w)); G.append((b,hyps,errs,w))
lp=torch.log_softmax(lg,-1)
l3,_=L3.mwer_fused(lp,fl,G3,4.0); l0,_=ML.mwer_loss(lp,fl,G,4.0)
assert torch.allclose(l3,l0,atol=1e-9), (float(l3),float(l0)); print('equivalence sans offset ok %.6f'%float(l3))
l4,_=L3.mwer_fused(lp,fl,[(b,h,e,o+7.0*(b+1),w) for b,h,e,o,w in G3],4.0)
assert torch.allclose(l3,l4,atol=1e-9); print('invariance decalage par clip ok')
g5=[]; tgt=0.0; tope=0.0
for b,h,e,o,w in G3:
    o2=np.zeros(len(h)); j=int(np.argmin(e)); o2[j]=1e4; g5.append((b,h,e,o2,w)); tgt+=w*(e[j]-e.mean()); tope+=w*e[j]
l5,st=L3.mwer_fused(lp,fl,g5,4.0)
assert abs(float(l5)-tgt/4.0)<1e-6 and abs(st['top_err']-tope/6.0)<1e-9; print('offset dominant ok')
l6,st6=L3.mwer_fused(lp,fl,[(b,h,e,rng.normal(size=len(h)),w) for b,h,e,o,w in G3],4.0); l6.backward()
assert torch.isfinite(lg.grad).all() and float(lg.grad.abs().sum())>0 and st6['finite']; print('gradients finis et non nuls ok')
lg2=lg.detach().clone().requires_grad_(True); g7=[(b,h,e,np.linspace(0,1,len(h)),w) for b,h,e,o,w in G3]
f=lambda x: L3.mwer_fused(torch.log_softmax(x,-1),fl,g7,4.0)[0]
l7=f(lg2); l7.backward(); ga=float(lg2.grad[10,1,5])
x=lg.detach().clone(); x[10,1,5]+=1e-6; xp=float(f(x)); x[10,1,5]-=2e-6; xm=float(f(x))
gn=(xp-xm)/2e-6; assert abs(ga-gn)<1e-5*max(1,abs(gn)), (ga,gn); print('gradient numerique ok %.3e %.3e'%(ga,gn))
print('TEST_OK')
