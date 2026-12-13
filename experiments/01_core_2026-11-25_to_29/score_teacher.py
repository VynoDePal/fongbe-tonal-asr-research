import json, sys, glob
sys.path.insert(0,'/workspace/zindi/official')
from score import measure, tokens
R=[]
for f in sorted(glob.glob(sys.argv[1])): R+=[json.loads(l) for l in open(f,encoding='utf-8')]
ctc=json.load(open('/workspace/zindi/logs/error_analysis.json'))
print('clips',len(R),'hyp vides',sum(1 for x in R if not x['hyp'].strip()))
for g in ('general','religieux'):
    pairs=[(x['ref'],x['hyp']) for x in R if x['group']==g and tokens(x['ref'])]
    me=measure(pairs)
    print(g,'n',len(pairs),'professeur',round(me['score'],5),'TER',round(me['TER_conditional'],4),'SER_sans_tons',round(me['segmental_SER_without_tones'],4))
    for k in ('glouton','faisceau_lm'):
        c=ctc[g+'/'+k]['measure']; print('   CTC',k,c['score'],'TER',c['TER_conditional'],'SER_sans_tons',c['segmental_SER_without_tones'])
x=R[0]; print('exemple hyp:',x['hyp'][:110]); print('        ref:',x['ref'][:110])

