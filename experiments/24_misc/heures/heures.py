# Heures d'audio par source (disponible / utilise a l'entrainement). Comptages seulement, aucun texte affiche.
import csv,json,os,unicodedata
S='/workspace/zindi/data'; Z='/workspace/zindi'; J='/workspace/ext/jml'
def rows(p,enc='utf-8-sig'): return list(csv.DictReader(open(p,encoding=enc)))
def h(rs,k='duration'): return round(sum(float(r[k]) for r in rs)/3600,1)
def norm(t): return ' '.join(unicodedata.normalize('NFC',t or '').split())
out={}
rel=rows(S+'/Train_reliable.csv'); bib=rows(S+'/Train_religious.csv'); unc=rows(S+'/Train_uncertain.csv'); test=rows(S+'/Test.csv')
relt=[r for r in rel if r['recommended_validation']!='1']; relv=[r for r in rel if r['recommended_validation']=='1']
bibt=[r for r in bib if r['book']!='JDG']; bibv=[r for r in bib if r['book']=='JDG']
out['zindi_fiable']=dict(total_clips=len(rel),total_h=h(rel),entrainement_clips=len(relt),entrainement_h=h(relt),validation_clips=len(relv),validation_h=h(relv))
out['zindi_religieux']=dict(total_clips=len(bib),total_h=h(bib),entrainement_clips=len(bibt),entrainement_h=h(bibt),validation_JDG_clips=len(bibv),validation_JDG_h=h(bibv))
UD={r['id']:float(r['duration']) for r in unc}
lab=list(csv.DictReader(open(Z+'/diag_unc/full/sel/train_lam12_m2.csv',encoding='utf-8')))
out['zindi_incertain']=dict(total_clips=len(unc),total_h=h(unc),etiquettes_corrigees_utilisees_clips=len(lab),etiquettes_corrigees_utilisees_h=round(sum(UD[r['id']] for r in lab if r['id'] in UD)/3600,1))
tr=rows(J+'/transcribed.csv'); ZT=set(norm(r['transcription']) for r in rel)
ex=[r for r in tr if norm(r['transcription']) not in ZT]
jx=list(csv.DictReader(open(Z+'/diag_jml/jml_extra.csv',encoding='utf-8')))
out['jml_transcrit']=dict(total_clips=len(tr),total_h=h(tr),deja_dans_zindi_fiable_clips=len(tr)-len(ex),nouveaux_clips=len(ex),nouveaux_h=h(ex),utilises_clips=len(jx),utilises_h=h(jx))
un=rows(J+'/untranscribed.csv'); pl=list(csv.DictReader(open(Z+'/diag_jmlpl/sel/labels_m2.csv',encoding='utf-8')))
cand=list(csv.DictReader(open(Z+'/diag_jmlpl/unt_candidates.csv',encoding='utf-8')))
out['jml_pseudo']=dict(non_transcrit_total_clips=len(un),non_transcrit_total_h=h(un),candidats_clips=len(cand),candidats_h=h(cand),retenus_marge2_clips=len(pl),retenus_marge2_h=h(pl))
out['test_h']=None
print(json.dumps(out,ensure_ascii=False,indent=1))
