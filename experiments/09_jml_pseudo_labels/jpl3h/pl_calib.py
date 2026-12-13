# Calibration des marges de pseudo-etiquetage sur la validation : pour chaque formule de score et chaque seuil de marge,
# part des clips retenus et erreur syllabique (distance officielle / syllabes de reference) de l'etiquette choisie et de la sortie de production.
import sys,glob,json,pickle,argparse
import numpy as np
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ap=argparse.ArgumentParser(); ap.add_argument('--nbdir',required=True); ap.add_argument('--sels',required=True)
ap.add_argument('--margins',default='0,1,2,3,4'); ap.add_argument('--out',required=True)
A=ap.parse_args(); MS=[float(v) for v in A.margins.split(',')]
NB={}
for f in sorted(glob.glob(A.nbdir+'/nb_*.pkl')):
    for x in pickle.load(open(f,'rb'))['items']: NB[x['id']]=x
RES={}
for spec in A.sels.split(','):
    name,d=spec.split('=',1); rows=[]
    for r in pickle.load(open(d+'/sel_all.pkl','rb'))['items']:
        x=NB[r['id']]; R=tokens(x['ref_raw'],False)
        if not R: continue
        dp=_distance(R,tokens(x['prod'],False)) if x['prod'] else len(R)
        rows.append((r['margin'],r['nsyl'],r['dur'],len(R),_distance(R,tokens(r['text'],False)),dp,1 if x['protocol']=='general' else 0))
    a=np.array(rows,dtype=np.float64); mg,ns,du,nr,dl,dp,ge=a.T
    def ser(k,v): return round(float(v[k].sum()/max(1.0,nr[k].sum())),4) if k.any() else None
    out=dict(clips=len(a),erreur_etiquette_toutes=ser(ns>=0,dl),erreur_production_toutes=ser(ns>=0,dp),seuils={})
    for m in MS:
        k=(mg>=m)&(ns>=2)
        out['seuils']['marge>=%g'%m]=dict(clips_pct=round(100*float(k.mean()),1),heures_pct=round(100*float(du[k].sum()/du.sum()),1),
            erreur_etiquette=ser(k,dl),erreur_production=ser(k,dp),erreur_etiquette_general=ser(k&(ge==1),dl),erreur_etiquette_religieux=ser(k&(ge==0),dl),
            erreur_etiquette_rejetes=ser((~k),dl))
    RES[name]=out
json.dump(RES,open(A.out,'w'),indent=1,ensure_ascii=False)
for n,o in RES.items(): print('RES',n,json.dumps(o,ensure_ascii=False),flush=True)
print('FIN_CALIB',flush=True)
