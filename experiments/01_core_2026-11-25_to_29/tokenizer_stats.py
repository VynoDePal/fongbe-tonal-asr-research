import csv, sys, collections, unicodedata, re, math
B=sys.argv[1]
sys.path.insert(0,B+'/data')
from syllabify import syllabify, tonal_target
rows=lambda f: list(csv.DictReader(open(B+'/data/'+f+'.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious')
tr=[r for r in rel if r['recommended_validation']!='1']+[r for r in bib if r['book']!='JDG']
va=[r for r in rel if r['recommended_validation']=='1']+[r for r in bib if r['book']=='JDG']
def syl(r): return syllabify(r['transcription'] or '').split()
def words(r): return ' '.join(tonal_target(r['transcription'] or '').split()).split()
S=collections.Counter(); W=collections.Counter(); base=collections.Counter()
rate_s=[]; rate_c=[]
for r in tr:
    s=syl(r); S.update(s); W.update(words(r)); base.update(re.sub('[0-9]','',t) for t in s)
    d=float(r['duration'] or 0)
    if d>0:
        rate_s.append(len(s)/d)
        rate_c.append(len(unicodedata.normalize('NFD',' '.join((r['transcription'] or '').split())))/d)
print('train lignes',len(tr),'| syllabes tonales distinctes',len(S),'| bases sans ton',len(base),'| mots distincts',len(W))
tot=sum(S.values())
for k in (100,200,300,500,1000):
    print('  couverture des',k,'syllabes les plus frequentes : %.2f %%'%(100*sum(c for _,c in S.most_common(k))/tot))
print('  syllabes vues >=5 fois',sum(1 for c in S.values() if c>=5))
vs=collections.Counter(); vw=collections.Counter()
for r in va: vs.update(syl(r)); vw.update(words(r))
oov_s=sum(c for t,c in vs.items() if t not in S)/sum(vs.values())
oov_w=sum(c for t,c in vw.items() if t not in W)/sum(vw.values())
print('validation : syllabes inconnues %.3f %% | mots inconnus %.2f %%'%(100*oov_s,100*oov_w))
q=lambda v,p: sorted(v)[int(p*(len(v)-1))]
print('debit par seconde (mediane / p99 / max) : syllabes %.1f / %.1f / %.1f ; caracteres NFD %.1f / %.1f / %.1f (trames CTC : 50/s)'%(q(rate_s,.5),q(rate_s,.99),max(rate_s),q(rate_c,.5),q(rate_c,.99),max(rate_c)))
print('exemple :',syllabify(tr[0]['transcription'])[:100])

