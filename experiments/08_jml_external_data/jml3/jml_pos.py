# Position dans transcribed.csv des fichiers de l'archive 000 et des clips JML absents de Zindi (comptages seulement).
import sys,os,csv,json,unicodedata,collections
J=sys.argv[1]; X=sys.argv[2]; S='/workspace/zindi/data'
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def norm(t): return ' '.join(unicodedata.normalize('NFC',t or '').split())
tr=rows(J+'/transcribed.csv')
ZT=set(norm(r['transcription']) for r in rows(S+'/Train_reliable.csv'))
pres=[i for i,r in enumerate(tr) if os.path.exists(os.path.join(X,r['audio_path']))]
ex=[i for i,r in enumerate(tr) if norm(r['transcription']) not in ZT]
out=dict(lignes=len(tr),archive000_min=min(pres),archive000_max=max(pres),archive000_n=len(pres),archive000_contigu=(max(pres)-min(pres)+1==len(pres)),
  extra_n=len(ex),extra_min=min(ex),extra_max=max(ex),extra_par_tranche_8355=dict(collections.Counter(i//8355 for i in ex)),
  premier_id_extra=tr[ex[0]]['id'],dernier_id_extra=tr[ex[-1]]['id'])
print(json.dumps(out,ensure_ascii=False))
