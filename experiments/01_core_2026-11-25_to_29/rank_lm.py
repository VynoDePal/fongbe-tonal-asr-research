import json, sys
r=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
r.sort(key=lambda x:0.68*x['general'][1]+0.32*x['religieux'][1])
for x in r[:int(sys.argv[2]) if len(sys.argv)>2 else 14]:
    print(x['lm'],x['alpha'],x['beta'],x['beam'],'gen',x['general'],'rel',x['religieux'],'mix %.3f'%(0.68*x['general'][1]+0.32*x['religieux'][1]),'rtf',x['dec_rtf'])

