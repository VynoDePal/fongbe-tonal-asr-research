# Separation des locuteurs Zindi (entrainement fiable / validation) et locuteurs des clips JML nouveaux. Comptages seulement.
import sys,os,csv,json,unicodedata
J='/workspace/ext/jml'; S='/workspace/zindi/data'
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def norm(t): return ' '.join(unicodedata.normalize('NFC',t or '').split())
rel=rows(S+'/Train_reliable.csv'); tr=rows(J+'/transcribed.csv')
ZT=set(norm(r['transcription']) for r in rel)
ex=[r for r in tr if norm(r['transcription']) not in ZT]
st={r['speaker_id'] for r in rel if r['recommended_validation']!='1'}; sv={r['speaker_id'] for r in rel if r['recommended_validation']=='1'}
exist=sum(1 for r in ex if os.path.exists(os.path.join(J,'x67',r['audio_path'])))
out=dict(loc_train=len(st),loc_val=len(sv),loc_communs=len(st&sv),extra=len(ex),extra_fichiers_presents=exist,
  extra_loc_val=sum(1 for r in ex if r['speaker_id'] in sv),extra_loc_train=sum(1 for r in ex if r['speaker_id'] in st),
  extra_loc_nouveaux=sum(1 for r in ex if r['speaker_id'] not in st|sv),extra_duree_max=max(float(r['duration']) for r in ex))
print(json.dumps(out))
