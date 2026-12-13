# Recouvrement par duree exacte (en-tete WAV) entre les audios du test Zindi et le corpus JML. Comptages seulement.
import sys,csv,wave,collections,json,unicodedata
J=sys.argv[1]; S='/workspace/zindi/data'
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def norm(t): return ' '.join(unicodedata.normalize('NFC',t or '').split())
tr=rows(J+'/transcribed.csv'); un=rows(J+'/untranscribed.csv')
rel=rows(S+'/Train_reliable.csv'); test=rows(S+'/Test.csv')
ZT=set(norm(r['transcription']) for r in rel)
extra=[r for r in tr if norm(r['transcription']) not in ZT]
def dur(p):
    with wave.open(S+'/'+p) as w: return w.getnframes()/w.getframerate()
td=[round(dur(r['audio_path']),2) for r in test]
def cnt(rs): return collections.Counter(round(float(r['duration']),2) for r in rs)
CE=cnt(extra); CU=cnt(un); CR=cnt(rel); CA=cnt(tr)
out=dict(test_clips=len(test),test_h=round(sum(td)/3600,1),jml_extra_clips=len(extra),jml_extra_h=round(sum(float(r['duration']) for r in extra)/3600,1),
  test_duree_dans_jml_extra=round(sum(1 for d in td if CE[d]>0)/len(td),4),
  test_duree_dans_jml_non_transcrit=round(sum(1 for d in td if CU[d]>0)/len(td),4),
  test_duree_dans_zindi_reliable=round(sum(1 for d in td if CR[d]>0)/len(td),4),
  hist_test=dict(collections.Counter(td).most_common(5)),hist_extra=dict(CE.most_common(5)),
  locuteurs_extra=len({r['speaker_id'] for r in extra}),locuteurs_extra_aussi_dans_reliable=len({r['speaker_id'] for r in extra}&{r['speaker_id'] for r in rel}),
  exemple_ids_locuteurs_zindi=sorted({r['speaker_id'] for r in rel})[:3])
# comparaison de la distribution : multiset intersection test vs extra
CT=collections.Counter(td)
out['intersection_multiset_test_extra']=sum(min(CT[d],CE[d]) for d in CT)
out['intersection_multiset_test_non_transcrit']=sum(min(CT[d],CU[d]) for d in CT)
print(json.dumps(out,ensure_ascii=False,indent=1))
