# Syllabes les plus confondues entre aigu (1) et sans ton, pour la combinaison (regle logit > 0.005).
import json, sys, re, collections
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens
from rapidfuzz.distance import Levenshtein
def split(t): return re.sub('[0-9]','',t), ''.join(sorted(re.sub('[^0-9]','',t)))
def load(f): return {r['id']:r for r in (json.loads(l) for l in open(f,encoding='utf-8'))}
C=load(sys.argv[1]); S=load(sys.argv[2])
for g in ('general','religieux'):
    ids=[i for i in C if C[i]['group']==g]
    up=collections.Counter(); down=collections.Counter(); occ0=collections.Counter(); occ1=collections.Counter(); ctx=collections.defaultdict(collections.Counter)
    for i in ids:
        c=C[i]; s=S[i]; h=s['hyp'] if (s['logit']-c['logit'])>0.005 else c['hyp']
        R=[split(t) for t in tokens(c['ref'],False)]; H=[split(t) for t in h.split()]
        rb=[b for b,_ in R]; hb=[b for b,_ in H]
        for op in Levenshtein.opcodes(rb,hb):
            if op.tag!='equal': continue
            for k in range(op.src_end-op.src_start):
                j=op.src_start+k; b,t=R[j]; ht=H[op.dest_start+k][1]
                if t=='': occ0[b]+=1
                if t=='1': occ1[b]+=1
                if t=='' and ht=='1': up[b]+=1; ctx[b]['+'+(R[j+1][0] if j+1<len(R) else '#')]+=1
                if t=='1' and ht=='': down[b]+=1; ctx[b]['-'+(R[j+1][0] if j+1<len(R) else '#')]+=1
    tot=sum(up.values())+sum(down.values())
    allb=collections.Counter(); allb.update(up); allb.update(down)
    print('=== partie',g,'| confusions aigu <-> sans ton :',tot,'(sans ton -> aigu',sum(up.values()),', aigu -> sans ton',sum(down.values()),')')
    print('base   | confusions | part cumulee | sans->aigu (sur occurrences sans ton) | aigu->sans (sur occurrences aigu) | syllabe suivante la plus frequente')
    cum=0
    for b,n in allb.most_common(20):
        cum+=n
        nx=', '.join('%s %d'%(k,v) for k,v in ctx[b].most_common(3))
        print('%-6s | %5d | %5.1f %% | %4d / %6d (%.1f %%) | %4d / %6d (%.1f %%) | %s'%(b,n,100*cum/tot,up[b],occ0[b],100*up[b]/max(occ0[b],1),down[b],occ1[b],100*down[b]/max(occ1[b],1),nx))
    for k in (5,10,20,50): print('   top %d bases : %.1f %% des confusions'%(k,100*sum(n for _,n in allb.most_common(k))/tot))
# coherence des references : meme mot ecrit avec et sans aigu dans les donnees d entrainement fiables
import csv
from syllabify import tonal_target, syllabify
rows=list(csv.DictReader(open('/workspace/zindi/data/Train_reliable.csv',encoding='utf-8-sig')))
w=collections.defaultdict(collections.Counter)
for r in rows:
    if r['recommended_validation']=='1': continue
    for word in tonal_target(r['transcription'] or '').split():
        sy=syllabify(word)
        if len(sy.split())==1:
            b,t=split(sy)
            if t in ('','1'): w[b][t]+=1
print('=== mots d une syllabe dans Train_reliable (hors validation) : repartition sans ton / aigu')
for b in sorted(w,key=lambda x:-sum(w[x].values()))[:15]:
    n=sum(w[b].values()); print('   %-6s %6d occurrences | sans ton %.1f %% | aigu %.1f %%'%(b,n,100*w[b]['']/n,100*w[b]['1']/n))
print('FIN_LISTE')
