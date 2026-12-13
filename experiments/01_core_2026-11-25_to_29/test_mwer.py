# Verifications de la perte MWER (CPU, double precision).
import sys, itertools, math
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/workspace/zindi/scripts'); sys.path.insert(0,'/workspace/zindi/official')
import mwer_lib as M
from score import tokens
torch.manual_seed(0)
# 1) probabilite CTC d'une hypothese = somme exacte sur tous les chemins
T,V=6,4; lp=F.log_softmax(torch.randn(T,V,dtype=torch.double),-1); worst=0.0
allp=np.array(list(itertools.product(range(V),repeat=T))); coll=M.collapse_rows(allp)
pp=np.exp(np.array([sum(lp[t,p[t]].item() for t in range(T)) for p in allp]))
for y in [(1,),(1,2),(2,2),(1,2,3),(3,1,3)]:
    tot=float(sum(q for q,c in zip(pp,coll) if c==y))
    nll=F.ctc_loss(lp[:,None],torch.tensor([y]),torch.tensor([T]),torch.tensor([len(y)]),blank=0,reduction='none')
    worst=max(worst,abs(math.exp(-nll.item())-tot))
print('1. P_CTC(h|x) vs enumeration de 4096 chemins : ecart max %.2e'%worst); assert worst<1e-10
# 2) differentiabilite : gradcheck analytique vs differences finies
lg=torch.randn(8,2,5,dtype=torch.double,requires_grad=True); fl=torch.tensor([8,7])
groups=[(0,[(1,2),(1,3),(2,)],np.array([0.0,0.5,1.0]),1.0),(1,[(4,),(4,4),(3,4)],np.array([0.2,0.2,0.6]),2.0)]
f=lambda x: M.mwer_loss(F.log_softmax(x,-1),fl,groups,3.0)[0]
ok=torch.autograd.gradcheck(f,(lg,),eps=1e-6,atol=1e-6)
g=torch.autograd.grad(f(lg),lg)[0]
print('2. gradcheck',ok,'| norme du gradient %.4f | trames hors longueur sans gradient %s'%(float(g.norm()),bool(g[7,1].abs().max()==0))); assert ok and g.norm()>0
# 3) direction : la descente fait baisser l'erreur attendue et monte la meilleure hypothese
x=lg.detach().clone().requires_grad_(True); opt=torch.optim.SGD([x],lr=0.5)
def stats(x):
    lpx=F.log_softmax(x,-1); nll=F.ctc_loss(lpx[:,[0,0,0]],torch.tensor([1,2,1,3,2]),torch.tensor([8,8,8]),torch.tensor([2,2,1]),blank=0,reduction='none')
    return torch.softmax(-nll,0).detach().numpy(), M.mwer_loss(lpx,fl,groups,3.0)[1]['exp_err']
p0,e0=stats(x)
for _ in range(50): opt.zero_grad(); f(x).backward(); opt.step()
p1,e1=stats(x)
print('3. erreur attendue %.4f -> %.4f | p(meilleure hyp) %.3f -> %.3f'%(e0,e1,p0[0],p1[0])); assert e1<e0 and p1[0]>p0[0]
# 4) diversite de l'echantillonnage
gen=torch.Generator(); gen.manual_seed(0)
h_conf,nd_c,_=M.nbest_sample(torch.randn(60,6)*8,48,16,1.0,gen); h_flat,nd_f,_=M.nbest_sample(torch.randn(60,6)*0.5,48,16,1.0,gen)
print('4. hypotheses distinctes : modele sur %d (sur 49 tirages %d) | modele hesitant %d (%d)'%(len(h_conf),nd_c,len(h_flat),nd_f)); assert len(h_flat)==16 and len(set(h_flat))==16
# 5) erreur Zindi : identique = 0, ton modifie > 0, poids sqrt(L)
r=tokens('Un nɔ́ ɖu nǔ',False)
e_same=M.zindi_err(r,'un nɔ́ ɖu nǔ'); e_tone=M.zindi_err(r,'un nɔ ɖu nǔ')
print('5. erreur Zindi identique %.3f | un ton change %.3f | tokens ref %s'%(e_same,e_tone,r)); assert e_same==0 and e_tone>0
print('TEST_OK')
