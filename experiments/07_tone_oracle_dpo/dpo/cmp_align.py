# Bootstrap apparie entre deux selections (sel_avg70_v.py --dump) alignees par identifiant ; argv[1] = ancien (reference), argv[2] = nouveau, argv[3] = sortie.
import pickle,sys,json
import numpy as np
K=pickle.load(open(sys.argv[1],'rb')); X=pickle.load(open(sys.argv[2],'rb'))
px={i:j for j,i in enumerate(X['ids'])}
kk=np.array([j for j,i in enumerate(K['ids']) if i in px]); xx=np.array([px[K['ids'][j]] for j in kk])
EVAL=np.asarray(K['EVAL'])[kk]; TUNE=np.asarray(K['TUNE'])[kk]; GEN=np.asarray(K['GEN'])[kk]; W=np.asarray(K['W'])[kk]
assert (np.asarray(X['TUNE'])[xx]==TUNE).all(), 'decoupage different'
def r5(v): return round(float(v),5)
def comp(e,s):
    g=s&GEN; r=s&~GEN; a=(W[g]*e[g]).sum()/W[g].sum(); b=(W[r]*e[r]).sum()/W[r].sum()
    return dict(general=r5(a),religieux=r5(b),composite=r5(a+0.5*b))
rng=np.random.default_rng(20261130)
IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bc(e1)-bc(e0)
    return dict(delta=r5(comp(e1,EVAL)['composite']-comp(e0,EVAL)['composite']),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4),
        ameliores_pct=round(100*float((e1<e0-1e-12)[EVAL].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[EVAL].mean()),1))
out=dict(clips=int(len(kk)),ancien=len(K['ids']),nouveau=len(X['ids']))
for key in ('eprod','A_e','best_e'):
    e0=np.asarray(K[key])[kk]; e1=np.asarray(X[key])[xx]
    out[key]=dict(ancien=dict(reglage=comp(e0,TUNE),test=comp(e0,EVAL)),nouveau=dict(reglage=comp(e1,TUNE),test=comp(e1,EVAL)),nouveau_vs_ancien=boot(e1,e0))
out['nouveau_choix_vs_ancien_A']=boot(np.asarray(X['best_e'])[xx],np.asarray(K['A_e'])[kk])
print('RESUME',sys.argv[2],'vs',sys.argv[1],json.dumps(out,ensure_ascii=False),flush=True)
json.dump(out,open(sys.argv[3],'w'),indent=1,ensure_ascii=False)
