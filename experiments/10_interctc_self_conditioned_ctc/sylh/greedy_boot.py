# Decodage glouton des log-probabilites de validation et bootstrap apparie (meme decoupage reglage/test et meme ponderation que sel_avg70_v.py).
# Usage : greedy_boot.py REF nom=fichier.pkl ... sortie.json
import sys,pickle,math,json,numpy as np
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ref=sys.argv[1]; MODELS=dict(x.split('=',1) for x in sys.argv[2:-1]); OUT=sys.argv[-1]
TID={x['id'] for x in pickle.load(open(S+'/diag_wnb/nb_1000.pkl','rb'))['items']}
def load(p):
    D=pickle.load(open(p,'rb')); voc=D['vocab']; out={}
    for x in D['items']:
        s=[]; prev=-1
        for i in x['lp'].argmax(-1).tolist():
            if i!=prev and i!=0: s.append(voc[i])
            prev=i
        R=tokens(x['ref'],False)
        if not R: continue
        out[x['id']]=(x['group']=='general',math.sqrt(len(R)),_distance(R,tokens(' '.join(''.join(s).split()),False))/len(R))
    return out
RS={n:load(p) for n,p in MODELS.items()}
ids=sorted(set.intersection(*[set(v) for v in RS.values()]))
GEN=np.array([RS[ref][i][0] for i in ids]); W=np.array([RS[ref][i][1] for i in ids]); TUNE=np.array([i in TID for i in ids]); EVAL=~TUNE
E={n:np.array([RS[n][i][2] for i in ids]) for n in RS}
def r5(v): return round(float(v),5)
def comp(e,s):
    g=s&GEN; r=s&~GEN; a=(W[g]*e[g]).sum()/W[g].sum(); b=(W[r]*e[r]).sum()/W[r].sum(); return dict(general=r5(a),religieux=r5(b),composite=r5(a+0.5*b))
rng=np.random.default_rng(20261130); IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bcomp(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
OUTD={}
for n in RS:
    o=dict(reglage=comp(E[n],TUNE),test=comp(E[n],EVAL))
    if n!=ref:
        d=bcomp(E[n])-bcomp(E[ref])
        o['bootstrap_vs_'+ref]=dict(delta=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4),
            ameliores_pct=round(100*float((E[n]<E[ref]-1e-12)[EVAL].mean()),1),degrades_pct=round(100*float((E[n]>E[ref]+1e-12)[EVAL].mean()),1))
    OUTD[n]=o; print('GLOUTON',n,json.dumps(o),flush=True)
json.dump(OUTD,open(OUT,'w'),indent=1)
