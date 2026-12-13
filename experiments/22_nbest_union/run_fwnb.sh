#!/bin/bash
# Oracle N-best (lecture seule) : fwft4 vs a3h (KenLM AJ_5, faisceau 32 -> 16), metrique officielle, composite = general + 0.5 x religieux.
cd /workspace/zindi || exit 1
mkdir -p diag_fwnb
python3 -I - <<'PY'
import sys,pickle,json
sys.path.insert(0,'/workspace/zindi/official')
from score import measure, tokens, _distance
TID={x['id'] for x in pickle.load(open('diag_wnb/nb_1000.pkl','rb'))['items']}
def load(f):
    D=pickle.load(open(f,'rb')); out={}
    for x in D['items']:
        H=sorted([h for h in x['hyps'] if h.get('rank32') is not None and h['rank32']>=0],key=lambda h:h['rank32'])
        out[x['id']]=dict(g=x['group'],ref=x['ref'] or '',hyps=[h['text'] for h in H])
    return out
A=load('diag_avgsc/nb_avgsc3h.pkl'); F=load('diag_fwft3/nb_fwft4.pkl')
ids=[i for i in A if i in F and tokens(A[i]['ref'],False)]
def err(ref,h):
    R=tokens(ref,False); return _distance(R,tokens(h,False))/max(1,len(R))
def best(ref,hs):
    return min(hs,key=lambda h:err(ref,h)) if hs else ''
def comp(pairs_by_group):
    r={}
    for g in ('general','religieux'):
        p=pairs_by_group.get(g,[])
        r[g]=round(float(measure(p)['score']),5) if p else None
    r['composite']=round(r['general']+0.5*r['religieux'],5)
    return r
res={}
for part,sel in (('test',lambda i:i not in TID),('reglage',lambda i:i in TID)):
    P=[i for i in ids if sel(i)]
    row={}
    for name,S in (('a3h',A),('fwft4',F)):
        for k in (1,2,4,8,16):
            pg={}
            for i in P: pg.setdefault(S[i]['g'],[]).append((S[i]['ref'],best(S[i]['ref'],S[i]['hyps'][:k])))
            row['%s@%d'%(name,k)]=comp(pg)
        row[name+'_nhyp_moy']=round(sum(len(S[i]['hyps']) for i in P)/len(P),2)
    for k in (1,4,16):
        pg={}
        for i in P: pg.setdefault(A[i]['g'],[]).append((A[i]['ref'],best(A[i]['ref'],A[i]['hyps'][:k]+F[i]['hyps'][:k])))
        row['union@%d'%k]=comp(pg)
    # par clip : qui a la meilleure hypothese oracle@16
    wa=wf=eq=0; top_a=top_f=top_eq=0
    for i in P:
        ea=err(A[i]['ref'],best(A[i]['ref'],A[i]['hyps'])); ef=err(F[i]['ref'],best(F[i]['ref'],F[i]['hyps']))
        wa+=ea<ef; wf+=ef<ea; eq+=ea==ef
        ta=err(A[i]['ref'],A[i]['hyps'][0] if A[i]['hyps'] else ''); tf=err(F[i]['ref'],F[i]['hyps'][0] if F[i]['hyps'] else '')
        top_a+=ta<tf; top_f+=tf<ta; top_eq+=ta==tf
    n=len(P)
    row['clips']=n
    row['oracle16_meilleur_pct']={'a3h':round(100*wa/n,1),'fwft4':round(100*wf/n,1),'egal':round(100*eq/n,1)}
    row['top1_meilleur_pct']={'a3h':round(100*top_a/n,1),'fwft4':round(100*top_f/n,1),'egal':round(100*top_eq/n,1)}
    res[part]=row
json.dump(res,open('diag_fwnb/oracle.json','w'),indent=1)
for part in res:
    r=res[part]; print('==',part,'clips',r['clips'],'nhyp a3h',r['a3h_nhyp_moy'],'fwft4',r['fwft4_nhyp_moy'])
    for k in (1,2,4,8,16): print('  @%-2d a3h %.5f | fwft4 %.5f'%(k,r['a3h@%d'%k]['composite'],r['fwft4@%d'%k]['composite']), 'gen/rel a3h',r['a3h@%d'%k]['general'],r['a3h@%d'%k]['religieux'],'fw',r['fwft4@%d'%k]['general'],r['fwft4@%d'%k]['religieux'])
    for k in (1,4,16): print('  union@%d %.5f'%(k,r['union@%d'%k]['composite']))
    print('  oracle16 meilleur',r['oracle16_meilleur_pct'],'top1 meilleur',r['top1_meilleur_pct'])
PY

