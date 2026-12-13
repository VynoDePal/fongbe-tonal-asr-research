# Analyse des erreurs ton par ton : caracteres, syllabique et combinaison (regle logit > 0.005).
import json, sys, re, collections
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens
from rapidfuzz.distance import Levenshtein
NAMES={'':'sans ton','1':'aigu','2':'grave','3':'caron','4':'circonflexe','5':'macron'}
def split(t):
    return re.sub('[0-9]','',t), ''.join(sorted(re.sub('[^0-9]','',t)))
def load(f):
    return {r['id']:r for r in (json.loads(l) for l in open(f,encoding='utf-8'))}
C=load(sys.argv[1]); S=load(sys.argv[2])
systems={'caracteres':{},'syllabique':{},'combinaison':{}}
for i,c in C.items():
    s=S[i]
    systems['caracteres'][i]=c['hyp']; systems['syllabique'][i]=s['hyp']
    systems['combinaison'][i]=s['hyp'] if (s['logit']-c['logit'])>0.005 else c['hyp']
for g in ('general','religieux'):
    ids=[i for i in C if C[i]['group']==g]
    print('=== partie',g,'|',len(ids),'clips')
    refcount=collections.Counter()
    res={}
    for name,H in systems.items():
        conf=collections.Counter(); dele=collections.Counter(); basesub=collections.Counter()
        for i in ids:
            R=[split(t) for t in tokens(C[i]['ref'],False)]
            Hh=[split(t) for t in H[i].split()]
            if name=='caracteres':
                for b,t in R: refcount[t]+=1
            rb=[b for b,_ in R]; hb=[b for b,_ in Hh]
            for op in Levenshtein.opcodes(rb,hb):
                if op.tag=='equal':
                    for k in range(op.src_end-op.src_start):
                        conf[(R[op.src_start+k][1],Hh[op.dest_start+k][1])]+=1
                elif op.tag=='delete':
                    for k in range(op.src_start,op.src_end): dele[R[k][1]]+=1
                elif op.tag=='replace':
                    for k in range(op.src_start,op.src_end): basesub[R[k][1]]+=1
        res[name]=(conf,dele,basesub)
    tones=[t for t,_ in refcount.most_common()]
    tot=sum(refcount.values())
    print('ton ref | part des syllabes | erreur de ton quand la base est juste : caracteres / syllabique / combinaison | base fausse ou oubliee (combinaison)')
    for t in tones:
        row=[]
        for name in systems:
            conf=res[name][0]; n=sum(v for (a,b),v in conf.items() if a==t); e=sum(v for (a,b),v in conf.items() if a==t and b!=t)
            row.append('%.1f %%'%(100*e/max(n,1)))
        conf,dele,bs=res['combinaison']
        print('%-12s %6d (%4.1f %%) | %s | %.1f %%'%(NAMES.get(t,t),refcount[t],100*refcount[t]/tot,' / '.join(row),100*(dele[t]+bs[t])/refcount[t]))
    conf=res['combinaison'][0]
    print('confusions principales (combinaison, base juste) :')
    for (a,b),v in sorted(((k,v) for k,v in conf.items() if k[0]!=k[1]),key=lambda x:-x[1])[:10]:
        n=sum(w for (x,y),w in conf.items() if x==a)
        print('   %-12s -> %-12s %5d  (%.1f %% des %s)'%(NAMES.get(a,a),NAMES.get(b,b),v,100*v/n,NAMES.get(a,a)))
    for name in systems:
        conf=res[name][0]; n=sum(conf.values()); e=sum(v for (a,b),v in conf.items() if a!=b)
        miss=sum(v for (a,b),v in conf.items() if a!='' and b==''); extra=sum(v for (a,b),v in conf.items() if a=='' and b!='')
        print('   %-12s erreurs de ton %.2f %% des syllabes alignees | ton oublie %d | ton ajoute %d | ton remplace %d'%(name,100*e/n,miss,extra,e-miss-extra))
print('FIN_TONS')
