# Evaluation KenLM A_5 (decode(), faisceau 32) de plusieurs pkl de log-probabilites de validation.
# Reglage alpha/beta sur les 1000 clips nb_1000, test sur les 2590 autres, bootstrap apparie vs le modele de reference.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,math,json,argparse,time
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ap=argparse.ArgumentParser()
ap.add_argument('--models',required=True)
ap.add_argument('--ref',default='w2v')
ap.add_argument('--out',required=True)
ap.add_argument('--procs',type=int,default=12)
ap.add_argument('--lm',default=S+'/lm/A_5.bin')
ap.add_argument('--uni',default=S+'/lm/A.unigrams.txt')
A=ap.parse_args()
GRID=[(a,b) for a in (0.3,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]
TID={x['id'] for x in pickle.load(open(S+'/diag_wnb/nb_1000.pkl','rb'))['items']}
G={}; IT=[]; LAB=[]
def init():
    from pyctcdecode import build_ctcdecoder
    uni=open(A.uni,encoding='utf-8').read().split()
    G['d']={ab:build_ctcdecoder(LAB,kenlm_model_path=A.lm,unigrams=uni,alpha=ab[0],beta=ab[1]) for ab in GRID}
def job(i):
    x=IT[i]; lp=x['lp'].astype(np.float32)
    lp=lp-np.log(np.exp(lp).sum(-1,keepdims=True))
    return [' '.join(G['d'][ab].decode(lp,beam_width=32).split()) for ab in GRID]
RES={}; ERR={}; META=None
t0=time.time()
for spec in A.models.split(','):
    name,f=spec.split('=',1)
    D=pickle.load(open(f,'rb')); voc=D['vocab']; IT=D['items']; LAB=['']+voc[1:]
    with Pool(A.procs,initializer=init) as p: H=p.map(job,range(len(IT)),chunksize=8)
    ids=[x['id'] for x in IT]
    if META is None:
        keep=[j for j,x in enumerate(IT) if tokens(x['ref'],False)]
        META=dict(ids=[ids[j] for j in keep],G=np.array([IT[j]['group']=='general' for j in keep]),T=np.array([ids[j] in TID for j in keep]),
                  W=np.array([math.sqrt(len(tokens(IT[j]['ref'],False))) for j in keep]),R=[tokens(IT[j]['ref'],False) for j in keep])
    pos={i:j for j,i in enumerate(ids)}
    E=np.array([[_distance(R,tokens(H[pos[i]][g],False))/len(R) for g in range(len(GRID))] for i,R in zip(META['ids'],META['R'])])
    ERR[name]=E
    print('decode',name,'%.0fs'%(time.time()-t0),flush=True)
Gm,T,W=META['G'],META['T'],META['W']
def comp(e,m):
    g=m&Gm; r=m&~Gm
    a=float((W[g]*e[g]).sum()/W[g].sum()); b=float((W[r]*e[r]).sum()/W[r].sum()); return dict(general=round(a,5),religieux=round(b,5),composite=round(a+0.5*b,5))
rng=np.random.default_rng(20261130)
IG=np.where(~T&Gm)[0]; IR=np.where(~T&~Gm)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
fixed=GRID.index((0.5,0.5)); best={}
for n,E in ERR.items():
    tv=[comp(E[:,g],T)['composite'] for g in range(len(GRID))]; b=int(np.argmin(tv)); best[n]=b
    RES[n]=dict(regle=dict(alpha=GRID[b][0],beta=GRID[b][1],reglage=round(tv[b],5)),test_regle=comp(E[:,b],~T),test_fixe_0p5=comp(E[:,fixed],~T),
               grille_test={'%g_%g'%ab:comp(E[:,g],~T)['composite'] for g,ab in enumerate(GRID)})
eref=ERR[A.ref][:,best[A.ref]]; erf=ERR[A.ref][:,fixed]
for n,E in ERR.items():
    if n==A.ref: continue
    for lab,e1,e0 in (('regle',E[:,best[n]],eref),('fixe_0p5',E[:,fixed],erf)):
        d=bc(e1)-bc(e0)
        RES[n]['bootstrap_vs_'+A.ref+'_'+lab]=dict(delta=round(comp(e1,~T)['composite']-comp(e0,~T)['composite'],5),ic95=[round(float(np.percentile(d,2.5)),5),round(float(np.percentile(d,97.5)),5)],p_aucun_gain=round(float((d>=0).mean()),4),
            ameliores_pct=round(100*float((e1<e0-1e-12)[~T].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[~T].mean()),1))
json.dump(RES,open(A.out,'w'),indent=1,ensure_ascii=False)
for n,v in RES.items():
    print('RES',n,json.dumps({k:v[k] for k in v if k!='grille_test'},ensure_ascii=False),flush=True)
print('FIN_EVAL %.0fs'%(time.time()-t0),flush=True)
