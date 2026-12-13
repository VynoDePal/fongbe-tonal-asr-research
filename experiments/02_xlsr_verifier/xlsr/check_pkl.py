# Compare le pickle de log-probabilites XLS-R prolonge a celui de KD INT8 (vocabulaire, identifiants, formes).
import pickle, sys
A = pickle.load(open(sys.argv[1], 'rb'))
B = pickle.load(open(sys.argv[2], 'rb'))
print('cles', list(A.keys()), list(B.keys()))
print('vocab_egal', A['vocab'] == B['vocab'], len(A['vocab']), len(B['vocab']))
ia = {x['id']: x for x in A['items']}
ib = {x['id']: x for x in B['items']}
com = set(ia) & set(ib)
print('items', len(ia), len(ib), 'communs', len(com))
k = next(iter(com))
print('cles_item', list(B['items'][0].keys()))
print('formes', ia[k]['lp'].shape, ib[k]['lp'].shape, ib[k]['lp'].dtype, 'dur', ia[k]['dur'], ib[k]['dur'])
d = [abs(float(ia[i]['dur']) - float(ib[i]['dur'])) for i in com]
print('ecart_dur_max', max(d))
r = [ia[i]['lp'].shape[0] / max(1, ib[i]['lp'].shape[0]) for i in com]
print('ratio_trames_kd_sur_xlsr min/max', min(r), max(r))
