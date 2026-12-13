# Resultats des variantes d'inference CPU (out.VARIANTE.k.csv) sur val_check : score officiel, longueurs, sorties vides. Lecture seule.
import sys,csv,json,glob,os,collections
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import measure
from syllabify import syllabify
O=sys.argv[1]
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))
G=collections.defaultdict(dict)
for f in sorted(glob.glob(O+'/out.*.csv')):
    v=os.path.basename(f).split('.')[1]
    for r in csv.DictReader(open(f,encoding='utf-8')): G[v][r['id']]=r['transcription']
ST={}
for f in glob.glob(O+'/stats.*.json'):
    d=json.load(open(f)); s=ST.setdefault(d['variant'],[0.0,0.0,0]); s[0]+=d['temps_s']; s[1]+=d['audio_s']; s[2]+=d['eos_forces']
for v,H in sorted(G.items()):
    if len(H)!=len(rows): print('INCOMPLET',v,len(H)); continue
    P=[(r['transcription'] or '',H[r['id']]) for r in rows]; m=measure(P)
    ns=[len(syllabify(a).split()) for a,_ in P]; nh=[len(syllabify(b).split()) for _,b in P]; st=ST.get(v)
    print('RES',v,json.dumps(dict(score=round(float(m['score']),5),TSER=round(float(m['TSER']),5),TER_cond=round(float(m['TER_conditional']),5),syllabes=sum(nh),ref=sum(ns),
        vides=sum(1 for x in nh if x==0),courts=sum(1 for a,b in zip(ns,nh) if b<0.5*a),rtf_parallele=(round(st[0]/st[1],3) if st else None),eos_forces=(st[2] if st else None))))
