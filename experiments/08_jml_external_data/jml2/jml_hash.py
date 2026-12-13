# Empreintes des echantillons PCM (sans en-tete) : archive JML extraite contre audios Zindi (test, fiable, religieux, incertain).
# Comptages seulement, aucun texte affiche.
import sys,os,csv,wave,hashlib,json,collections
JX=sys.argv[1]; JCSV=sys.argv[2]; S='/workspace/zindi/data'
def h(p):
    with wave.open(p) as w: return hashlib.sha1(w.readframes(w.getnframes())).hexdigest(), w.getnframes()
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
jml={}
for r in rows(JCSV):
    p=os.path.join(JX,r['audio_path'])
    if os.path.exists(p): jml[r['id']]=p
JH={}; JN=collections.Counter()
for i,p in jml.items():
    d,n=h(p); JH[d]=i; JN[n]+=1
out=dict(jml_fichiers_extraits=len(JH))
for name,f in (('test','Test.csv'),('reliable','Train_reliable.csv'),('religious','Train_religious.csv'),('uncertain','Train_uncertain.csv')):
    rs=rows(S+'/'+f); m=0; mn=0
    for r in rs:
        d,n=h(S+'/'+r['audio_path'])
        if d in JH: m+=1
        if JN[n]>0: mn+=1
    out[name]=dict(clips=len(rs),audio_identique_dans_archive=m,meme_nb_echantillons=mn)
    print(name,json.dumps(out[name]),flush=True)
print('RESULTAT',json.dumps(out,ensure_ascii=False),flush=True)
