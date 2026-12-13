# Recouvrement texte/locuteurs/durees entre le corpus JML-fon-speech-v1 (metadonnees) et les CSV Zindi.
# Aucune transcription n'est affichee : uniquement des comptages.
import sys,csv,unicodedata,collections,json
J=sys.argv[1]; S='/workspace/zindi/data'
def norm(t): return ' '.join(unicodedata.normalize('NFC',t or '').split())
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
tr=rows(J+'/transcribed.csv'); un=rows(J+'/untranscribed.csv')
rel=rows(S+'/Train_reliable.csv'); bib=rows(S+'/Train_religious.csv'); unc=rows(S+'/Train_uncertain.csv'); test=rows(S+'/Test.csv')
hrs=lambda rs: round(sum(float(r['duration']) for r in rs)/3600,1)
out=dict(jml_transcrit=len(tr),jml_transcrit_h=hrs(tr),jml_non_transcrit=len(un),jml_non_transcrit_h=hrs(un),
  jml_locuteurs=len({r['speaker_id'] for r in tr}|{r['speaker_id'] for r in un}),colonnes_zindi_reliable=list(rel[0].keys()),colonnes_zindi_test=list(test[0].keys()))
JT=collections.Counter(norm(r['transcription']) for r in tr)
sets=dict(reliable_train=[r for r in rel if r['recommended_validation']!='1'],reliable_validation=[r for r in rel if r['recommended_validation']=='1'],
  religious=bib,uncertain=unc)
for k,rs in sets.items():
  tx=[norm(r['transcription']) for r in rs]
  out['texte_present_dans_jml_'+k]=dict(clips=len(rs),identiques=sum(1 for t in tx if t in JT),part=round(sum(1 for t in tx if t in JT)/max(1,len(rs)),4))
Z=set(norm(r['transcription']) for rs in sets.values() for r in rs)
out['jml_texte_absent_de_zindi']=sum(1 for t in JT if t not in Z)
out['jml_clips_texte_absent_de_zindi']=sum(c for t,c in JT.items() if t not in Z)
# durees arrondies au 1/100 s comme signature faible
def dk(r): return round(float(r['duration']),2)
JD=collections.Counter(dk(r) for r in tr+un)
for k,rs in list(sets.items())+[('test',test)]:
  if 'duration' in rs[0]: out['duree_presente_dans_jml_'+k]=round(sum(1 for r in rs if JD[dk(r)]>0)/len(rs),4)
out['speaker_cols_zindi']=[c for c in rel[0].keys() if 'speak' in c.lower() or 'contrib' in c.lower()]
print(json.dumps(out,ensure_ascii=False,indent=1))
