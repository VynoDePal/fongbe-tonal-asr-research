import json,sys
L=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
L.sort(key=lambda d:d['general'][1]+d['religieux'][1])
for d in L[:int(sys.argv[2]) if len(sys.argv)>2 else 12]: print(d['lm'],d['alpha'],d['beta'],d['beam'],d['general'],d['religieux'],d['dec_rtf'])
