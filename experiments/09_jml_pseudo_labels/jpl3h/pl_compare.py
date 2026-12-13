# Compare les nouvelles pseudo-etiquettes (a3h + XLS-R) aux anciennes (w2vjml_ext + CTC 1B, marge >= 2, 67,3 h) : heures retenues par seuil,
# heures en plus, clips nouveaux, clips communs avec le meme texte, anciens clips non retenus. Comptages seulement.
import csv,json,pickle,argparse
ap=argparse.ArgumentParser(); ap.add_argument('--old',required=True); ap.add_argument('--oldall',required=True); ap.add_argument('--new',required=True)
ap.add_argument('--margins',default='1,2,3,4'); ap.add_argument('--out',required=True)
A=ap.parse_args(); MS=[float(v) for v in A.margins.split(',')]
old={r['id']:(r['transcription'],float(r['duration'])) for r in csv.DictReader(open(A.old,encoding='utf-8'))}
OA={r['id']:r for r in pickle.load(open(A.oldall,'rb'))['items']}
new=pickle.load(open(A.new+'/sel_all.pkl','rb'))['items']
oh=sum(d for _,d in old.values())/3600
h=lambda rs: round(sum(r['dur'] for r in rs)/3600,1)
same_all=[r for r in new if r['id'] in OA]
RES=dict(ancien_m2=dict(clips=len(old),heures=round(oh,1)),clips_nouveau_passage=len(new),heures_nouveau_passage=h(new),
    meme_choix_que_ancien_tous_clips_pct=round(100*sum(r['text']==OA[r['id']]['text'] for r in same_all)/max(1,len(same_all)),1),seuils={})
for m in MS:
    keep=[r for r in new if r['margin']>=m and r['nsyl']>=2]; ids={r['id'] for r in keep}
    nouv=[r for r in keep if r['id'] not in old]; comm=[r for r in keep if r['id'] in old]
    perdus=[d for i,(t,d) in old.items() if i not in ids]
    RES['seuils']['marge>=%g'%m]=dict(clips=len(keep),heures=h(keep),heures_en_plus_vs_ancien=round(h(keep)-oh,1),
        clips_nouveaux=len(nouv),heures_nouvelles=h(nouv),clips_communs=len(comm),
        communs_meme_texte_pct=round(100*sum(r['text']==old[r['id']][0] for r in comm)/max(1,len(comm)),1),
        anciens_non_retenus=len(perdus),heures_anciens_non_retenus=round(sum(perdus)/3600,1))
json.dump(RES,open(A.out,'w'),indent=1,ensure_ascii=False)
print('RESUME',json.dumps(RES,ensure_ascii=False),flush=True)
