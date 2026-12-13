# n-gramme directement sur les syllabes tonales (chaque syllabe = un mot du modele de langue).
import csv, sys, os, subprocess, collections
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import syllabify
NL=chr(10); D=S+'/data'; O=S+'/lm'; K=S+'/kenlm/build/bin'
rows=lambda f: list(csv.DictReader(open(f'{D}/{f}.csv',encoding='utf-8-sig')))
rel=rows('Train_reliable'); bib=rows('Train_religious')
A=[syllabify(r['transcription'] or '') for r in rel if r['recommended_validation']!='1']+[syllabify(r['transcription'] or '') for r in bib if r['book']!='JDG']
lines=[l for l in A if l]
open(O+'/SYP.txt','w',encoding='utf-8').write(NL.join(lines)+NL)
cnt=collections.Counter(w for l in lines for w in l.split())
open(O+'/SYP.unigrams.txt','w',encoding='utf-8').write(NL.join(cnt))
print('SYP',len(lines),'lignes',len(cnt),'syllabes',flush=True)
for n in (4,5,6,7,8):
    arpa=f'{O}/SYP_{n}.arpa'
    subprocess.run(f'{K}/lmplz -o {n} --discount_fallback -S 3G -T {O} < {O}/SYP.txt > {arpa}',shell=True,check=True,stderr=subprocess.DEVNULL)
    subprocess.run(f'{K}/build_binary trie {arpa} {O}/SYP_{n}.bin',shell=True,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    os.remove(arpa); print('SYP',n,'%.1f Mo'%(os.path.getsize(f'{O}/SYP_{n}.bin')/1e6),flush=True)
print('FIN_BUILD')
