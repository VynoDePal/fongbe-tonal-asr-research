# Sous-ensemble du N-best de production limite aux clips d'un fichier de log-probabilites.
import pickle, argparse
ap=argparse.ArgumentParser(); ap.add_argument('--nb',required=True); ap.add_argument('--lp',required=True); ap.add_argument('--out',required=True)
a=ap.parse_args()
ids={x['id'] for x in pickle.load(open(a.lp,'rb'))['items']}
D=pickle.load(open(a.nb,'rb')); D['items']=[x for x in D['items'] if x['id'] in ids]
pickle.dump(D,open(a.out,'wb')); print('FIN_SUBSET',len(D['items']),'/',len(ids))
