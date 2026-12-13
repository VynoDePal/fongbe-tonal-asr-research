# Vocabulaire des syllabes sans tons (bases de la syllabification officielle) sur les transcriptions d'entrainement uniquement
# (fiable hors validation, religieux hors JDG, incertaines corrigees, JML transcrit + pseudo-etiquettes). Syllabes vues >= 3 fois.
import csv,json,collections,sys
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from scctc_h import syl_bases
def rows(p): return list(csv.DictReader(open(p,encoding='utf-8-sig')))
D=S+'/data'
T=[r['transcription'] for r in rows(D+'/Train_reliable.csv') if r['recommended_validation']!='1']
T+=[r['transcription'] for r in rows(D+'/Train_religious.csv') if r['book']!='JDG']
T+=[r['transcription'] for r in rows(S+'/diag_unc/full/sel/train_lam12_m2.csv')]
T+=[r['transcription'] for r in rows(S+'/diag_jmlpl/extra_jml_pl.csv')]
C=collections.Counter(b for t in T for b in syl_bases(t))
keep=sorted(b for b,n in C.items() if n>=3)
sym=['<blank>','<unk>']+keep
tot=sum(C.values())
V=[r['transcription'] for r in rows(D+'/Train_reliable.csv') if r['recommended_validation']=='1']+[r['transcription'] for r in rows(D+'/Train_religious.csv') if r['book']=='JDG']
K=set(keep); VB=[b for t in V for b in syl_bases(t)]
json.dump({'symbols':sym,'min_count':3},open(sys.argv[1],'w',encoding='utf-8'),ensure_ascii=False)
print('VOCAB_SYL',json.dumps(dict(textes=len(T),syllabes_distinctes=len(C),gardees=len(keep),vocab=len(sym),couverture_train=round(sum(C[b] for b in keep)/tot,5),couverture_validation=round(sum(1 for b in VB if b in K)/max(1,len(VB)),5),syllabes_par_texte=round(tot/len(T),2))),flush=True)
