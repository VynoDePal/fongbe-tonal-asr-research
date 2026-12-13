# Selection MBR sur le N-best a3h + AJ_5 (idee 2e WAXAL). Aucun entrainement.
# Posterior p_i ~ exp(score_i / T), score = comb32 (pyctcdecode) ou ctc + a*lmU ; perte = distance syllabique officielle.
# Reglage (source, T) sur TUNE, test sur EVAL, bootstrap apparie contre top1 et contre la production a3h+XLS-R (eprod).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,json,math,argparse,time
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ap=argparse.ArgumentParser(); ap.add_argument('--nb',required=True); ap.add_argument('--sel',required=True); ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=14)
A=ap.parse_args()
NB=pickle.load(open(A.nb,'rb'))['items']; SEL=pickle.load(open(A.sel,'rb'))
ids=SEL['ids']; pos={x['id']:i for i,x in enumerate(NB)}
assert all(i in pos for i in ids)
TS=[0.25,0.5,1.0,2.0,4.0,8.0]
SRC=[('comb',None),('ctclm',0.3),('ctclm',0.5),('ctclm',1.0)]
def job(i):
    x=NB[pos[ids[i]]]; H=x['hyps']; R=tokens(x['ref'],False)
    toks=[tokens(h['text'],False) for h in H]; n=len(H)
    eh=np.array([_distance(R,t)/len(R) if R else 0.0 for t in toks])
    D=np.zeros((n,n))
    for a in range(n):
        for b in range(a+1,n):
            d=_distance(toks[a],toks[b]); D[a,b]=D[b,a]=d
    L=np.array([max(len(t),1) for t in toks])
    out={}
    for src,al in SRC:
        sc=np.array([h['comb32'] if src=='comb' else h['ctc']+al*h['lmU'] for h in H],dtype=np.float64)
        for T in TS:
            z=sc/T; z=z-z.max(); p=np.exp(z); p/=p.sum()
            risk=(D/L[None,:])@p
            out[(src,al,T)]=float(eh[int(np.argmin(risk))])
    top=int(np.argmax([h['comb32'] for h in H]))
    return eh[0],eh[top],eh.min(),out
t0=time.time()
with Pool(A.procs) as p: RS=p.map(job,range(len(ids)),chunksize=16)
print('calcul %.0fs'%(time.time()-t0),flush=True)
W=SEL['W']; G=SEL['GEN']; TU=SEL['TUNE']; EV=SEL['EVAL']; m=W>0
e_r0=np.array([r[0] for r in RS]); e_top=np.array([r[1] for r in RS]); e_or=np.array([r[2] for r in RS]); eprod=SEL['eprod']
def comp(e,M):
    M=M&m; g=M&G; r=M&~G
    a=float((W[g]*e[g]).sum()/W[g].sum()); b=float((W[r]*e[r]).sum()/W[r].sum()); return dict(general=round(a,5),religieux=round(b,5),composite=round(a+0.5*b,5))
rng=np.random.default_rng(20261130)
IG=np.where(EV&m&G)[0]; IR=np.where(EV&m&~G)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bc(e1)-bc(e0); M=EV&m
    return dict(delta=round(comp(e1,EV)['composite']-comp(e0,EV)['composite'],5),ic95=[round(float(np.percentile(d,2.5)),5),round(float(np.percentile(d,97.5)),5)],p_aucun_gain=round(float((d>=0).mean()),4),ameliores_pct=round(100*float((e1<e0-1e-12)[M].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[M].mean()),1))
RES=dict(rang0=dict(reglage=comp(e_r0,TU),test=comp(e_r0,EV)),top1_comb=dict(reglage=comp(e_top,TU),test=comp(e_top,EV)),prod_a3h_xlsr=dict(reglage=comp(eprod,TU),test=comp(eprod,EV)),oracle=dict(test=comp(e_or,EV)),grille={})
best=None
for src,al in SRC:
    for T in TS:
        e=np.array([r[3][(src,al,T)] for r in RS]); k='%s_%s_T%s'%(src,al,T)
        RES['grille'][k]=dict(reglage=comp(e,TU)['composite'],test=comp(e,EV)['composite'])
        if best is None or RES['grille'][k]['reglage']<best[0]: best=(RES['grille'][k]['reglage'],k,e)
RES['mbr_choisi']=best[1]; eb=best[2]
RES['mbr_test']=comp(eb,EV); RES['boot_mbr_vs_top1']=boot(eb,e_top); RES['boot_mbr_vs_prod']=boot(eb,eprod)
json.dump(RES,open(A.out,'w'),indent=1,ensure_ascii=False)
for k in ('rang0','top1_comb','prod_a3h_xlsr','oracle','mbr_choisi','mbr_test','boot_mbr_vs_top1','boot_mbr_vs_prod'): print('RES',k,json.dumps(RES[k],ensure_ascii=False),flush=True)
for k,v in RES['grille'].items(): print('GRILLE',k,v,flush=True)
print('FIN %.0fs'%(time.time()-t0),flush=True)
