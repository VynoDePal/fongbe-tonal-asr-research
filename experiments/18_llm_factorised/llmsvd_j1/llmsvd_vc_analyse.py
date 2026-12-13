# Analyse clip par clip de val_check : sorties INT8 CPU des systemes s2000 et final du LLM factorise. Lecture seule.
import sys,csv,json,collections
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import measure
from syllabify import syllabify
import soundfile as sf
O=sys.argv[1]
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))
def load(tag):
    H={}
    for k in range(6):
        for r in csv.DictReader(open('%s/vc_%s_%d.csv'%(O,tag,k),encoding='utf-8')): H[r['id']]=r['transcription']
    return H
A=load('s2000'); B=load('final')
def rep(s):
    t=s.split(); best=0
    for n in (1,2,3):
        c=collections.Counter(tuple(t[i:i+n]) for i in range(len(t)-n+1)); best=max(best,max(c.values()) if c else 0)
    return best
R=[]
for r in rows:
    ref=r['transcription'] or ''; d=sf.info(S+'/data/'+r['audio_path']).duration
    a=A.get(r['id'],''); b=B.get(r['id'],'')
    ns=len(syllabify(ref).split()); na=len(syllabify(a).split()); nb=len(syllabify(b).split())
    sa=measure([(ref,a)])['score'] if ref.strip() else 0; sb=measure([(ref,b)])['score'] if ref.strip() else 0
    R.append(dict(id=r['id'],dur=d,ns=ns,na=na,nb=nb,sa=float(sa),sb=float(sb),repb=rep(syllabify(b)),ref=ref,b=b))
for tag,H in (('s2000',A),('final',B)):
    m=measure([(r['transcription'] or '',H.get(r['id'],'')) for r in rows])
    print('GLOBAL',tag,{k:round(float(m[k]),5) for k in ('score','TSER','TER_conditional') if k in m})
print('SYLLABES ref',sum(x['ns'] for x in R),'s2000',sum(x['na'] for x in R),'final',sum(x['nb'] for x in R))
print('DUREES max %.1f s, clips > 20 s : %d, > 30 s : %d'%(max(x['dur'] for x in R),sum(x['dur']>20 for x in R),sum(x['dur']>30 for x in R)))
print('CLIPS final pire',sum(x['sb']>x['sa']+1e-9 for x in R),'meilleur',sum(x['sb']<x['sa']-1e-9 for x in R),'egal',sum(abs(x['sb']-x['sa'])<=1e-9 for x in R))
print('RATIO longueur final/ref > 1.5 :',sum(x['nb']>1.5*max(1,x['ns']) for x in R),'< 0.5 :',sum(x['nb']<0.5*x['ns'] for x in R))
W=sorted(R,key=lambda x:-(x['sb']-x['sa'])*max(1,x['ns']))[:8]
for x in W:
    print('PIRE',x['id'],'duree %.1f'%x['dur'],'syl ref/s2000/final',x['ns'],x['na'],x['nb'],'score s2000 %.3f final %.3f'%(x['sa'],x['sb']),'repet_max',x['repb'])
    print('   REF',x['ref'][:180]); print('   HYP',x['b'][:260])
json.dump(R,open(O+'/vc_analyse.json','w'),ensure_ascii=False)
