# Variante de eval_lm_var.py : un seul KenLM (AJ_5), on soustrait une constante bp au log-prob du blanc (indice 0)
# puis on renormalise, avant le decodage pyctcdecode. Reglage (bp, alpha, beta) sur nb_1000, test sur les 2590 autres,
# bootstrap apparie contre bp=0 (alpha/beta re-optimises). Glouton aussi mesure pour chaque bp.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,math,json,argparse,time
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',required=True); ap.add_argument('--lm',required=True); ap.add_argument('--uni',required=True)
ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=14)
A=ap.parse_args()
BPS=[0.0,0.5,1.0,1.5,2.0,3.0]
GRID=[(a,b) for a in (0.3,0.5,0.75) for b in (0.0,0.5,1.0)]
TID={x['id'] for x in pickle.load(open(S+'/diag_wnb/nb_1000.pkl','rb'))['items']}
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; IT=D['items']; LAB=['']+voc[1:]; del D
G={}
def init():
    from pyctcdecode import build_ctcdecoder
    uni=open(A.uni,encoding='utf-8').read().split()
    G['d']={ab:build_ctcdecoder(LAB,kenlm_model_path=A.lm,unigrams=uni,alpha=ab[0],beta=ab[1]) for ab in GRID}
def greedy(lp):
    ids=lp.argmax(-1); out=[]; prev=-1
    for t in ids:
        t=int(t)
        if t!=prev and t!=0: out.append(LAB[t])
        prev=t
    return ' '.join(''.join(out).split())
def job(i):
    x=IT[i]; lp0=x['lp'].astype(np.float32)
    res=[]
    for bp in BPS:
        lp=lp0.copy(); lp[:,0]-=bp
        m=lp.max(-1,keepdims=True); lp=lp-(m+np.log(np.exp(lp-m).sum(-1,keepdims=True)))
        res.append([greedy(lp)]+[' '.join(G['d'][ab].decode(lp,beam_width=32).split()) for ab in GRID])
    return res
keep=[j for j,x in enumerate(IT) if tokens(x['ref'],False)]
Gm=np.array([IT[j]['group']=='general' for j in keep]); T=np.array([IT[j]['id'] in TID for j in keep])
W=np.array([math.sqrt(len(tokens(IT[j]['ref'],False))) for j in keep]); R=[tokens(IT[j]['ref'],False) for j in keep]
t0=time.time()
with Pool(A.procs,initializer=init) as p: H=p.map(job,range(len(IT)),chunksize=8)
print('decode %.0fs'%(time.time()-t0),flush=True)
NC=1+len(GRID)
E=np.array([[[_distance(R[k],tokens(H[j][b][c],False))/len(R[k]) for c in range(NC)] for b in range(len(BPS))] for k,j in enumerate(keep)])
def comp(e,m):
    g=m&Gm; r=m&~Gm
    a=float((W[g]*e[g]).sum()/W[g].sum()); b=float((W[r]*e[r]).sum()/W[r].sum()); return dict(general=round(a,5),religieux=round(b,5),composite=round(a+0.5*b,5))
rng=np.random.default_rng(20261130)
IG=np.where(~T&Gm)[0]; IR=np.where(~T&~Gm)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
RES={'bps':BPS,'grid':GRID,'par_bp':{}}
best_c={}
for bi,bp in enumerate(BPS):
    tv=[comp(E[:,bi,1+g],T)['composite'] for g in range(len(GRID))]; g=int(np.argmin(tv)); best_c[bi]=(1+g,tv[g])
    RES['par_bp'][str(bp)]=dict(glouton_test=comp(E[:,bi,0],~T),glouton_reglage=comp(E[:,bi,0],T),
        lm_regle=dict(alpha=GRID[g][0],beta=GRID[g][1],reglage=round(tv[g],5)),lm_test=comp(E[:,bi,1+g],~T))
bstar=min(best_c,key=lambda b:best_c[b][1])
RES['bp_choisi']=BPS[bstar]
e0=E[:,0,best_c[0][0]]
for bi,bp in enumerate(BPS):
    if bi==0: continue
    e1=E[:,bi,best_c[bi][0]]; d=bc(e1)-bc(e0)
    RES['par_bp'][str(bp)]['bootstrap_vs_bp0']=dict(delta=round(comp(e1,~T)['composite']-comp(e0,~T)['composite'],5),
        ic95=[round(float(np.percentile(d,2.5)),5),round(float(np.percentile(d,97.5)),5)],p_aucun_gain=round(float((d>=0).mean()),4),
        ameliores_pct=round(100*float((e1<e0-1e-12)[~T].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[~T].mean()),1))
json.dump(RES,open(A.out,'w'),indent=1,ensure_ascii=False)
for bp,v in RES['par_bp'].items(): print('RES',bp,json.dumps(v,ensure_ascii=False),flush=True)
print('BP_CHOISI',RES['bp_choisi'],flush=True)
print('FIN_EVAL %.0fs'%(time.time()-t0),flush=True)
