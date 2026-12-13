# Combinaison CTC caracteres + tete syllabique : choix par clip, regle apprise en validation croisee 2 plis.
import json, sys, math, random
import numpy as np
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance
C={}
for l in open(sys.argv[1],encoding='utf-8'):
    r=json.loads(l); C[r['id']]=r
S={}
for l in open(sys.argv[2],encoding='utf-8'):
    r=json.loads(l); S[r['id']]=r
order=list(C)
rg=random.Random(0)
gen=[i for i in order if C[i]['group']=='general']; rel=[i for i in order if C[i]['group']=='religieux']
SUB=set(rg.sample(gen,700)+rg.sample(rel,300))
F=['conf','logconf','minconf','logit','comb','margin']
rows=[]
for i in order:
    c=C[i]; s=S.get(i)
    if s is None: continue
    R=tokens(c['ref'],False)
    if not R: continue
    L=len(R)
    rows.append(dict(id=i,g=c['group'],w=math.sqrt(L),ec=_distance(R,c['hyp'].split())/L,es=_distance(R,s['hyp'].split())/L,
        same=c['hyp']==s['hyp'],x=[s[f]-c[f] for f in F]+[math.log((s['nsyl']+1)/(c['nsyl']+1))]))
NAMES=F+['lenratio']
def score(rr,pick):
    out={}
    for g in ('general','religieux'):
        q=[(r,p) for r,p in zip(rr,pick) if r['g']==g]
        out[g]=round(sum(r['w']*(r['es'] if p else r['ec']) for r,p in q)/sum(r['w'] for r,p in q),5)
    return out
def obj(rr,pick):
    s=score(rr,pick); return s['general']+0.5*s['religieux']
def report(name,pick):
    sub=[(r,p) for r,p in zip(rows,pick) if r['id'] in SUB]
    print(name.ljust(34),'validation complete',score(rows,pick),'| echantillon 1000',score([r for r,p in sub],[p for r,p in sub]),flush=True)
print('clips',len(rows),'| transcriptions identiques %.1f %%'%(100*sum(r['same'] for r in rows)/len(rows)),'| syllabique meilleur %.1f %% | caracteres meilleur %.1f %%'%(100*sum(r['es']<r['ec'] for r in rows)/len(rows),100*sum(r['ec']<r['es'] for r in rows)/len(rows)))
report('caracteres + 4-gramme',[False]*len(rows))
report('syllabique + n-gramme syllabes',[True]*len(rows))
report('oracle (meilleur des deux)',[r['es']<r['ec'] for r in rows])
idx=list(range(len(rows))); random.Random(1).shuffle(idx); folds=[set(idx[0::2]),set(idx[1::2])]
def thr_rule(k):
    pick=[False]*len(rows); ts=[]
    for f in (0,1):
        tr=[j for j in idx if j not in folds[f]]; te=[j for j in idx if j in folds[f]]
        vals=sorted(rows[j]['x'][k] for j in tr); cands=[vals[int(q*(len(vals)-1))] for q in np.linspace(0,1,101)]+[1e9,-1e9]
        best=min(cands,key=lambda t: obj([rows[j] for j in tr],[rows[j]['x'][k]>t for j in tr]))
        ts.append(best)
        for j in te: pick[j]=rows[j]['x'][k]>best
    return pick,ts
res=[]
for k,n in enumerate(NAMES):
    pick,ts=thr_rule(k); res.append((obj(rows,pick),n,pick,ts))
res.sort(key=lambda t:t[0])
for o,n,pick,ts in res[:3]:
    report('seuil sur '+n+' (hors pli)',pick); print('   seuils',[round(t,4) for t in ts],'| choisit syllabique %.1f %%'%(100*sum(pick)/len(pick)))
X=np.array([r['x'] for r in rows]); Y=np.array([1.0 if r['es']<r['ec'] else 0.0 for r in rows]); W=np.array([r['w']*abs(r['es']-r['ec'])+1e-9 for r in rows])
def fit(Xt,Yt,Wt):
    mu=Xt.mean(0); sd=Xt.std(0)+1e-9; Z=np.c_[(Xt-mu)/sd,np.ones(len(Xt))]; b=np.zeros(Z.shape[1])
    for _ in range(3000):
        p=1/(1+np.exp(-Z@b)); b-=0.5*(Z.T@(Wt*(p-Yt))/Wt.sum()+1e-3*np.r_[b[:-1],0])
    return mu,sd,b
pick=[False]*len(rows)
for f in (0,1):
    tr=np.array([j for j in idx if j not in folds[f]]); te=[j for j in idx if j in folds[f]]
    mu,sd,b=fit(X[tr],Y[tr],W[tr])
    for j in te: pick[j]=float(np.r_[(X[j]-mu)/sd,1]@b)>0
report('regression logistique (hors pli)',pick); print('   choisit syllabique %.1f %%'%(100*sum(pick)/len(pick)))
k=NAMES.index('logit')
for t in (-0.01,-0.005,0.0,0.0025,0.005,0.01):
    pk=[r['x'][k]>t for r in rows]; report('regle fixe logit > %g'%t,pk); print('   choisit syllabique %.1f %%'%(100*sum(pk)/len(pk)))
print('FIN_COMB')
