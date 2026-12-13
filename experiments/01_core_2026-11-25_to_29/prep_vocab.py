import sys, csv, json, collections, unicodedata
sys.path.append('/workspace/zindi/official')
from syllabify import tonal_target
D='/workspace/zindi/data'
def rows(f): return list(csv.DictReader(open(f'{D}/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious'); unc=rows('Train_uncertain')
books=collections.Counter()
for r in bib: books[r['book']]+=float(r['duration'])/3600
print('livres', len(books)); print(sorted(((k,round(v,2)) for k,v in books.items()), key=lambda x:x[1]))
train=[r for r in rel if r['recommended_validation']!='1']+bib
cnt=collections.Counter()
for r in train: cnt.update(tonal_target(r['transcription'] or ''))
syms=sorted(cnt)
vocab=['<blank>']+syms
json.dump({'symbols':vocab,'counts':{s:cnt[s] for s in syms}},open('/workspace/zindi/scripts/vocab_b1.json','w'),ensure_ascii=False,indent=0)
print('vocab',len(vocab),[unicodedata.name(s,repr(s)) if unicodedata.category(s).startswith('M') else s for s in syms])
oov=sum(1 for r in unc if set(tonal_target(r['transcription'] or ''))-set(syms))
print('uncertain avec symbole hors vocab',oov,'/',len(unc))

