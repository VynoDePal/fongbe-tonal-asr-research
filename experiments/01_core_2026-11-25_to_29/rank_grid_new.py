import json,sys
L=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
L.sort(key=lambda d:d['general'][0]+0.5*d['religieux'][0])
print('configurations',len(L))
for d in L[:10]: print(d['lm'],d['alpha'],d['beta'],d['beam'],'general',d['general'][0],'religieux',d['religieux'][0],'rtf',d['dec_rtf'])
print('glouton',[(d['general'][0],d['religieux'][0]) for d in L if d['lm']=='none'])
