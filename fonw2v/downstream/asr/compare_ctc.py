# Comparaison de deux fine-tunings CTC (hypotheses gloutonnes sans KenLM) : score officiel par groupe, composite
# general + 0,5 x religieux, bootstrap apparie par locuteur (general) et par chapitre (religieux).
import sys, csv, json, math, argparse, glob, re
import numpy as np
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens, _distance, measure
ap=argparse.ArgumentParser(); ap.add_argument('--a',required=True); ap.add_argument('--b',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261209); ap.add_argument('--books',default='JDG')
A=ap.parse_args(); books=set(A.books.split(','))
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
REF={}
for r in rows('Train_reliable'):
    if r['recommended_validation']=='1': REF[r['id']]=('general',r['speaker_id'],r['transcription'] or '')
for r in rows('Train_religious'):
    if r['book'] in books: REF[r['id']]=('religious',r['book']+'_'+r['chapter'],r['transcription'] or '')
na,da=A.a.split('=',1); nb,db=A.b.split('=',1)
def steps(d): return sorted(int(re.search(r'hyps_step(\d+)\.json$',f).group(1)) for f in glob.glob(d+'/hyps_step*.json'))
def hyps(d,s):
    H=json.load(open('%s/hyps_step%d.json'%(d,s),encoding='utf-8')); out={}
    for k in ('general','religious'): out.update(H[k])
    return out
ids=sorted(i for i in REF if tokens(REF[i][2],False))
G=np.array([REF[i][0]=='general' for i in ids]); Wt=np.array([math.sqrt(len(tokens(REF[i][2],False))) for i in ids])
units=[REF[i][1] for i in ids]
def official(H):
    o={}
    for g in ('general','religious'):
        o[g]=round(float(measure([(REF[i][2],H.get(i,'')) for i in ids if REF[i][0]==g])['score']),5)
    o['composite']=round(o['general']+0.5*o['religious'],5); return o
def errs(H): return np.array([_distance(tokens(REF[i][2],False),tokens(H.get(i,''),False))/len(tokens(REF[i][2],False)) for i in ids])
RES=dict(a=na,b=nb,clips=len(ids),pas={})
rng=np.random.default_rng(A.seed)
for s in sorted(set(steps(da))&set(steps(db))):
    Ha,Hb=hyps(da,s),hyps(db,s); ea,eb=errs(Ha),errs(Hb)
    comp={}
    for gname,gm in (('general',G),('religious',~G)):
        uu=sorted({units[k] for k in np.where(gm)[0]}); ux={u:j for j,u in enumerate(uu)}
        idx=np.array([ux[units[k]] for k in np.where(gm)[0]])
        sw=np.bincount(idx,weights=Wt[gm],minlength=len(uu)); sa=np.bincount(idx,weights=(Wt*ea)[gm],minlength=len(uu)); sb=np.bincount(idx,weights=(Wt*eb)[gm],minlength=len(uu))
        d=rng.integers(0,len(uu),(A.boot,len(uu)))
        comp[gname]=(sa[d].sum(1)/sw[d].sum(1),sb[d].sum(1)/sw[d].sum(1),len(uu))
    ba=comp['general'][0]+0.5*comp['religious'][0]; bb=comp['general'][1]+0.5*comp['religious'][1]; dd=bb-ba
    oa,ob=official(Ha),official(Hb)
    RES['pas'][str(s)]=dict(officiel={na:oa,nb:ob},delta_officiel_composite=round(ob['composite']-oa['composite'],5),
        bootstrap=dict(delta_moy=round(float(dd.mean()),5),ic95=[round(float(np.percentile(dd,2.5)),5),round(float(np.percentile(dd,97.5)),5)],p_aucun_gain=round(float((dd>=0).mean()),4),
                       unites=dict(general=comp['general'][2],religious=comp['religious'][2])),
        clips_ameliores_pct=round(100*float((eb<ea-1e-12).mean()),1),clips_degrades_pct=round(100*float((eb>ea+1e-12).mean()),1))
    print('RES pas',s,json.dumps(RES['pas'][str(s)],ensure_ascii=False),flush=True)
json.dump(RES,open(A.out,'w'),indent=1,ensure_ascii=False)
print('FIN_COMPARE',flush=True)
