# Modele de langue pour la tete syllabique : mots = syllabes concatenees, chacune suivie du marqueur '·'.
import csv, sys, os, subprocess, collections
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import syllabify, tonal_target
D=S+'/data'; O=S+'/lm'; K=S+'/kenlm/build/bin'; M='·'
rows=lambda f: list(csv.DictReader(open(f'{D}/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious')
def conv(t):
    out=[]
    for w in tonal_target(t or '').split():
        s=syllabify(w).split()
        if s: out.append(''.join(x+M for x in s))
    return ' '.join(out)
A=[conv(r['transcription']) for r in rel if r['recommended_validation']!='1']+[conv(r['transcription']) for r in bib if r['book']!='JDG']
FULL=A+[conv(r['transcription']) for r in rel if r['recommended_validation']=='1']+[conv(r['transcription']) for r in bib if r['book']=='JDG']
for name,lines in (('SA',A),('SFULL',FULL)):
    lines=[l for l in lines if l]
    open(f'{O}/{name}.txt','w',encoding='utf-8').write(chr(10).join(lines)+chr(10))
    words=collections.Counter(w for l in lines for w in l.split())
    open(f'{O}/{name}.unigrams.txt','w',encoding='utf-8').write(chr(10).join(words))
    print(name,len(lines),'lignes',len(words),'mots',flush=True)
for n in (3,4,5):
    arpa=f'{O}/SA_{n}.arpa'
    subprocess.run(f'{K}/lmplz -o {n} --discount_fallback -S 4G -T {O} < {O}/SA.txt > {arpa}',shell=True,check=True,stderr=subprocess.DEVNULL)
    subprocess.run(f'{K}/build_binary trie {arpa} {O}/SA_{n}.bin',shell=True,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    os.remove(arpa); print('SA',n,'%.1f Mo'%(os.path.getsize(f'{O}/SA_{n}.bin')/1e6),flush=True)
print('exemple',A[0][:120]); print('FIN')

