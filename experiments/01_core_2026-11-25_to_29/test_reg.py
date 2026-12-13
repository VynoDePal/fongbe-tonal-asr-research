# Tests unitaires OTC-T et CR-CTC (CPU double precision, plus mesure GPU).
import sys, itertools, math, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0,'/workspace/zindi/scripts')
import reg_lib as R
torch.manual_seed(0)
DT=torch.double
lsm=lambda x: F.log_softmax(x,-1)
# 1. chemins joker desactives = CTC exact
T,B,V=40,4,7
lp=lsm(torch.randn(T,B,V,dtype=DT))
ys=[[1,2,2,3],[4],[5,5,5],[1,2,3,4,5,6,1,2]]
fl=torch.tensor([40,33,25,40])
G=R.build_graph(ys,V,'cpu',DT)
lz=R.otc_logz(lp,fl,G,R.NEG,R.NEG)
nll=F.ctc_loss(lp,torch.tensor(sum(ys,[])),fl,torch.tensor([len(y) for y in ys]),blank=0,reduction='none')
e1=float((lz+nll).abs().max())
print('1. OTC avec poids joker = -1e9 contre F.ctc_loss : ecart max %.2e'%e1); assert e1<1e-8
# 2. enumeration exhaustive des chemins (topologie CTC + graphe a jokers, somme sur toutes les derivations)
def collapse(p):
    out=[]; prev=None
    for s in p:
        if s!=prev: out.append(s)
        prev=s
    return [s for s in out if s!=0]
def Wd(z,y,wb,ws,STAR):
    U=len(y); Dp=[[0.0]*(U+1) for _ in range(len(z)+1)]; Dp[0][0]=1.0
    for i,s in enumerate(z):
        for k in range(U+1):
            v=Dp[i][k]
            if v==0: continue
            if s==STAR:
                Dp[i+1][k]+=v*math.exp(ws)
                if k<U: Dp[i+1][k+1]+=v*math.exp(wb)
            elif k<U and s==y[k]: Dp[i+1][k+1]+=v
    return Dp[len(z)][U]
T2,V2=6,4; STAR=V2
lp2=lsm(torch.randn(T2,1,V2,dtype=DT)); P=lp2[:,0].exp().numpy(); Pext=np.concatenate([P,P[:,1:].mean(1,keepdims=True)],1)
paths=list(itertools.product(range(V2+1),repeat=T2)); wb,ws=-1.3,-0.7; worst=0.0
def bf(y,wb,ws):
    tot=0.0
    for p in paths:
        w=Wd(collapse(p),y,wb,ws,STAR)
        if w: tot+=float(np.prod(Pext[np.arange(T2),list(p)]))*w
    return tot
for y in ([1],[1,2],[2,2],[1,2,1],[3,1,3]):
    tot=bf(y,wb,ws); lz2=R.otc_logz(lp2,torch.tensor([T2]),R.build_graph([y],V2,'cpu',DT),wb,ws)
    worst=max(worst,abs(math.exp(float(lz2))-tot)/tot)
print('2. OTC contre enumeration de %d chemins, 5 transcriptions (repetitions comprises) : ecart relatif max %.2e'%(len(paths),worst)); assert worst<1e-9
# 3. gradients analytiques contre differences finies
lp3=torch.randn(8,2,5,dtype=DT,requires_grad=True); G3=R.build_graph([[1,2],[3,3]],5,'cpu',DT)
ok=torch.autograd.gradcheck(lambda x: R.otc_logz(lsm(x),torch.tensor([8,7]),G3,-1.1,-0.6),(lp3,),eps=1e-6,atol=1e-6)
g3=torch.autograd.grad(R.otc_logz(lsm(lp3),torch.tensor([8,7]),G3,-1.1,-0.6).sum(),lp3)[0]
print('3. gradcheck',ok,'| trames au-dela de la longueur sans gradient',bool(g3[7,1].abs().max()==0)); assert ok and g3[7,1].abs().max()==0
# 4. occupation des arcs (nombre attendu de contournements et de boucles) contre derivee numerique de log Z
y=[1,2,1]; Gy=R.build_graph([y],V2,'cpu',DT); h=1e-5
_,occ=R.otc_occupancy(lp2,torch.tensor([T2]),Gy,wb,ws)
nb=float(occ[0][Gy['stype'][0]==3].sum()); ns=float(occ[0][Gy['stype'][0]==1].sum())
fb=(math.log(bf(y,wb+h,ws))-math.log(bf(y,wb-h,ws)))/(2*h); fs=(math.log(bf(y,wb,ws+h))-math.log(bf(y,wb,ws-h)))/(2*h)
print('4. contournements attendus %.6f (numerique %.6f) | boucles attendues %.6f (numerique %.6f)'%(nb,fb,ns,fs)); assert abs(nb-fb)<1e-6 and abs(ns-fs)<1e-6
# 5. monotonie et retour au CTC : l ecart decroit comme exp(w) et s annule a w=-60
lzs=[float(R.otc_logz(lp,fl,G,w,w).sum()) for w in (0.0,-2.0,-5.0,-25.0)]
d20=(R.otc_logz(lp,fl,G,-20.0,-20.0)+nll); d25=(R.otc_logz(lp,fl,G,-25.0,-25.0)+nll); d60=(R.otc_logz(lp,fl,G,-60.0,-60.0)+nll)
rat=(d20*math.exp(20.0))/(d25*math.exp(25.0))
print('5. log Z total pour w = 0 / -2 / -5 / -25 :',[round(v,4) for v in lzs],'| CTC',round(float(-nll.sum()),4),'| ecart(w=-20)/ecart(w=-25) normalise par exp(w) :',[round(v,4) for v in rat.tolist()],'| ecart max a w=-60 %.1e'%float(d60.abs().max()))
assert all(lzs[i]>=lzs[i+1] for i in range(3)) and lzs[3]>=float(-nll.sum())-1e-12 and bool(((rat-1).abs()<1e-3).all()) and float(d60.abs().max())<1e-12
# 6. CR-CTC : KL bidirectionnelle avec arret du gradient
la=torch.randn(2,10,7,dtype=DT,requires_grad=True); lb=torch.randn(2,10,7,dtype=DT,requires_grad=True)
mask=torch.ones(2,10,dtype=torch.bool); mask[1,7:]=False
L=R.cr_loss(la,lb,mask); ga,gb=torch.autograd.grad(L,(la,lb))
pa=torch.softmax(la,-1); pb=torch.softmax(lb,-1); m=mask[...,None].double()
ea=float((ga-0.5*(pa-pb)*m).abs().max()); eb=float((gb-0.5*(pb-pa)*m).abs().max())
z0=float(R.cr_loss(la,la,mask))
ref=0.5*float((((pb*(pb.log()-pa.log())).sum(-1)+(pa*(pa.log()-pb.log())).sum(-1))*mask).sum())
print('6. CR : KL identiques %.1e | valeur vs formule %.1e | gradient vs 1/2(p_a-p_b) %.1e / %.1e | trames de remplissage sans gradient %s'%(z0,abs(float(L)-ref),ea,eb,bool(ga[1,7:].abs().max()==0)))
assert z0==0 and abs(float(L)-ref)<1e-12 and ea<1e-12 and eb<1e-12 and ga[1,7:].abs().max()==0
# 7. masquage temporel interne de w2v-BERT (deux tirages independants = deux vues)
try:
    from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import _compute_mask_indices
    np.random.seed(0)
    for p_ in (0.05,0.125):
        m1=_compute_mask_indices((512,300),p_,10,min_masks=2); m2=_compute_mask_indices((512,300),p_,10,min_masks=2)
        print('7. masquage p=%g longueur 10 : trames masquees %.1f %% par vue, masquees dans les deux vues %.1f %%'%(p_,100*m1.mean(),100*(m1&m2).mean()))
except Exception as e: print('7. masquage non mesure',repr(e))
# 8. GPU : float32 contre double et cout reel (lot type 30 s)
if torch.cuda.is_available():
    d=torch.device('cuda',0); torch.manual_seed(1)
    lpg=lsm(torch.randn(300,3,36,dtype=DT)); yg=[list(np.random.randint(1,36,80)) for _ in range(3)]
    a64=R.otc_logz(lpg,torch.tensor([300,280,300]),R.build_graph(yg,36,'cpu',DT),-5.0,-5.0)
    a32=R.otc_logz(lpg.float().to(d),torch.tensor([300,280,300]),R.build_graph(yg,36,d,torch.float32),-5.0,-5.0)
    print('8a. float32 GPU contre double CPU : ecart relatif max %.2e'%float(((a32.double().cpu()-a64)/a64).abs().max()))
    for Bq,Tq,Uq in ((3,1500,420),(15,300,90)):
        x=torch.randn(Tq,Bq,36,device=d,requires_grad=True); yq=[list(np.random.randint(1,36,Uq)) for _ in range(Bq)]
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(d); t0=time.time()
        Gq=R.build_graph(yq,36,d); t1=time.time()
        lzq=R.otc_logz(lsm(x),torch.full((Bq,),Tq),Gq,-5.0,-5.0); lzq.sum().backward(); torch.cuda.synchronize()
        print('8b. lot %d x %d trames, %d tokens : graphe %.3fs, perte + gradient %.3fs, memoire %.2f Go'%(Bq,Tq,Uq,t1-t0,time.time()-t1,torch.cuda.max_memory_allocated(d)/1e9))
print('TEST_OK')
