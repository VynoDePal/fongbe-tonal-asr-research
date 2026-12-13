S='/workspace/zindi/scripts/'
NL=chr(10)
src=open(S+'train_w2vbert.py',encoding='utf-8').read()
a="ap.add_argument('--extra-ids',default='')"
b="    train+=[item(r) for r in rows('Train_uncertain') if r['id'] in keep]"+NL
assert src.count(a)==1 and src.count(b)==1, (src.count(a),src.count(b))
src=src.replace(a,a+NL+"ap.add_argument('--extra-labels',default='')")
add=NL.join(["if a.extra_labels:",
"    LAB={r['id']:r['transcription'] for r in csv.DictReader(open(a.extra_labels,encoding='utf-8'))}",
"    train+=[item(dict(r,transcription=LAB[r['id']])) for r in rows('Train_uncertain') if r['id'] in LAB]",
"    log('etiquettes corrigees',len(LAB))",""])
src=src.replace(b,b+add)
src='# Copie de train_w2vbert.py avec --extra-labels (etiquettes corrigees des incertaines).'+NL+src
open(S+'train_w2vbert_lab.py','w',encoding='utf-8').write(src)
print('copie ecrite')
