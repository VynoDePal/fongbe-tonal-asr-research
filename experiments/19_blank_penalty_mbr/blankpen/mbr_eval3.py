# MBR v3 : meme calcul que mbr_eval2 (a=0.3,b=1.0,T=4 choisi sur TUNE + grille), compare a la vraie production a3h+XLS-R (best_e).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,json
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
NB=pickle.load(open('diag_avgsc/nb_avgsc3h.pkl','rb'))['items']; SEL=pickle.load(open('diag_avgsc/sel_avgsc3h.pkl','rb'))
ids=SEL['ids']; pos={x['id']:i for i,x in enumerate(NB)}
TS=[0.5,1.0,2.0,4.0,8.0]; SRC=[(a,b) for a in (0.3,0.5) for b in (0.0,1.0)]
def job(i):
    x=NB[pos[ids[i]]]; H=x['hyps']; R=tokens(x['ref'],False)
    toks=[tokens(h['text'],False) for h in H]; n=len(H)
    eh=np.array([_distance(R,t)/len(R) if R else 0.0 for t in toks])
    D=np.zeros((n,n))
    for a in range(n):
        for b in range(a+1,n):
            d=_distance(toks[a],toks[b]); D[a,b]=D[b,a]=d
    L=np.array([max(len(t),1) for t in toks]); out={}
    for al,be in SRC:
        sc=np.array([h['ctc']+al*h['lmU']+be*h['nw'] for h in H],dtype=np.float64)
        for T in TS:
            z=sc/T; z=z-z.max(); p=np.exp(z); p/=p.sum(); risk=(D/L[None,:])@p
            out[(al,be,T)]=float(eh[int(np.argmin(risk))])
    return out
with Pool(14) as p: RS=p.map(job,range(len(ids)),chunksize=16)
W=SEL['W']; G=SEL['GEN']; TU=SEL['TUNE']; EV=SEL['EVAL']; m=W>0; prod=SEL['best_e']; r0=SEL['eprod']
def comp(e,M):
    M=M&m; g=M&G; r=M&~G
    a=float((W[g]*e[g]).sum()/W[g].sum()); b=float((W[r]*e[r]).sum()/W[r].sum()); return round(a+0.5*b,5)
rng=np.random.default_rng(20261130)
IG=np.where(EV&m&G)[0]; IR=np.where(EV&m&~G)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bc(e1)-bc(e0); M=EV&m
    return dict(delta=round(comp(e1,EV)-comp(e0,EV),5),ic95=[round(float(np.percentile(d,2.5)),5),round(float(np.percentile(d,97.5)),5)],p_aucun_gain=round(float((d>=0).mean()),4),ameliores_pct=round(100*float((e1<e0-1e-12)[M].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[M].mean()),1))
print('PROD a3h+XLSR reglage',comp(prod,TU),'test',comp(prod,EV))
print('RANG0 reglage',comp(r0,TU),'test',comp(r0,EV))
print('XLSR change le choix sur',round(100*float((np.abs(prod-r0)>1e-12)[m].mean()),1),'% des clips (difference d erreur)')
best=None
for key in RS[0]:
    e=np.array([r[key] for r in RS]); t=comp(e,TU)
    if best is None or t<best[0]: best=(t,key,e)
print('MBR choisi',best[1],'reglage',best[0],'test',comp(best[2],EV))
print('BOOT MBR vs PROD',json.dumps(boot(best[2],prod)))
np.save('diag_mbr2/e_mbr_best.npy',best[2])
print('FIN')
