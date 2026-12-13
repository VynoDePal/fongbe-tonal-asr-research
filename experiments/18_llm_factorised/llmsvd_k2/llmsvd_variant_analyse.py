# Comparaison des variantes d'inference du LLM factorise sur val_check (score officiel, longueurs, sorties vides). Lecture seule.
import sys,csv,json,glob
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import measure
from syllabify import syllabify
O=sys.argv[1]
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))
def rd(files):
    H={}
    for f in files:
        for r in csv.DictReader(open(f,encoding='utf-8')): H[r['id']]=r['transcription']
    return H
V={'s2000_int8':rd(sorted(glob.glob(S+'/diag_llmsvd/vc/vc_s2000_*.csv'))),'final_int8':rd(sorted(glob.glob(S+'/diag_llmsvd/vc/vc_final_*.csv')))}
for v in ('fp32','int8_mineos','int8_noout','int8_noout_mineos','fp32_mineos'):
    fs=sorted(glob.glob('%s/out.%s.[0-9].csv'%(O,v)))
    if fs: V['final_'+v]=rd(fs)
ST={}
for f in glob.glob(O+'/stats.*.json'):
    d=json.load(open(f)); s=ST.setdefault(d['variant'],[0.0,0.0,0])
    s[0]+=d['temps_s']; s[1]+=d['audio_s']; s[2]+=d['eos_forces']
for k,H in V.items():
    if len(H)!=len(rows): print('INCOMPLET',k,len(H)); continue
    P=[(r['transcription'] or '',H.get(r['id'],'')) for r in rows]
    m=measure(P); ns=[len(syllabify(a).split()) for a,_ in P]; nh=[len(syllabify(b).split()) for _,b in P]
    st=ST.get(k.replace('final_',''))
    print('RES',k,json.dumps(dict(score=round(float(m['score']),5),TSER=round(float(m['TSER']),5),TER_cond=round(float(m['TER_conditional']),5),
        syllabes=sum(nh),ref=sum(ns),vides=sum(1 for x in nh if x==0),courts=sum(1 for a,b in zip(ns,nh) if b<0.5*a),longs=sum(1 for a,b in zip(ns,nh) if b>1.5*max(1,a)),
        rtf_parallele=(round(st[0]/st[1],3) if st else None),eos_forces=(st[2] if st else None))))
