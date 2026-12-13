import sys, csv, json, collections
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import syllabify
rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious'); unc=rows('Train_uncertain')
keep=set(open(S+'/scripts/uncertain_keep.txt').read().split())
tr=[r for r in rel if r['recommended_validation']!='1']+[r for r in bib if r['book']!='JDG']+[r for r in unc if r['id'] in keep]
va=[r for r in rel if r['recommended_validation']=='1']+[r for r in bib if r['book']=='JDG']
cnt=collections.Counter()
for r in tr: cnt.update(syllabify(r['transcription'] or '').split())
syms=[s for s,_ in cnt.most_common()]
vocab=['<blank>',' ']+syms
json.dump({'symbols':vocab,'counts':dict(cnt)},open(S+'/scripts/vocab_syl.json','w'),ensure_ascii=False)
vc=collections.Counter()
for r in va: vc.update(syllabify(r['transcription'] or '').split())
oov=sum(c for s,c in vc.items() if s not in cnt)/sum(vc.values())
print('lignes train',len(tr),'| vocabulaire',len(vocab),'| syllabes vues <5 fois',sum(1 for c in cnt.values() if c<5),'| syllabes inconnues en validation %.3f %%'%(100*oov))
print('plus frequentes',syms[:15])

