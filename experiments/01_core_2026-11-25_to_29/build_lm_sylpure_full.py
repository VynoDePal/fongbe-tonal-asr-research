# n-gramme de syllabes FULL : toutes les transcriptions fiables + toute la Bible (validation et JDG compris).
import csv, sys, os, subprocess, collections
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import syllabify
NL=chr(10); D=S+'/data'; O=S+'/lm'; K=S+'/kenlm/build/bin'
rows=lambda f: list(csv.DictReader(open(f'{D}/{f}.csv',encoding='utf-8-sig')))
lines=[syllabify(r['transcription'] or '') for r in rows('Train_reliable')+rows('Train_religious')]
lines=[l for l in lines if l]
open(O+'/SYPF.txt','w',encoding='utf-8').write(NL.join(lines)+NL)
cnt=collections.Counter(w for l in lines for w in l.split())
open(O+'/SYPF.unigrams.txt','w',encoding='utf-8').write(NL.join(cnt))
print('SYPF',len(lines),'lignes',len(cnt),'syllabes',flush=True)
arpa=O+'/SYPF_4.arpa'
subprocess.run(f'{K}/lmplz -o 4 --discount_fallback -S 3G -T {O} < {O}/SYPF.txt > {arpa}',shell=True,check=True,stderr=subprocess.DEVNULL)
subprocess.run(f'{K}/build_binary trie {arpa} {O}/SYPF_4.bin',shell=True,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
os.remove(arpa); print('SYPF_4 %.1f Mo'%(os.path.getsize(O+'/SYPF_4.bin')/1e6)); print('FIN_BUILD')
