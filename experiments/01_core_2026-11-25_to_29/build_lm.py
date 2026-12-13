import csv, sys, os, subprocess, collections
sys.path.insert(0,'/workspace/zindi/official')
from syllabify import tonal_target
D='/workspace/zindi/data'; O='/workspace/zindi/lm'; os.makedirs(O,exist_ok=True)
K='/workspace/zindi/kenlm/build/bin'
def rows(f): return list(csv.DictReader(open(f'{D}/{f}.csv',encoding='utf-8-sig')))
norm=lambda t:' '.join(tonal_target(t or '').split())
rel=rows('Train_reliable'); bib=rows('Train_religious'); unc=rows('Train_uncertain')
A=[norm(r['transcription']) for r in rel if r['recommended_validation']!='1']+[norm(r['transcription']) for r in bib if r['book']!='JDG']
U=[norm(r['transcription']) for r in unc]
FULL=A+[norm(r['transcription']) for r in rel if r['recommended_validation']=='1']+[norm(r['transcription']) for r in bib if r['book']=='JDG']
corp={'A':A,'AU':A+U,'FULL':FULL,'FULLU':FULL+U}
for name,lines in corp.items():
    lines=[l for l in lines if l]
    open(f'{O}/{name}.txt','w',encoding='utf-8').write(chr(10).join(lines)+chr(10))
    words=collections.Counter(w for l in lines for w in l.split())
    open(f'{O}/{name}.unigrams.txt','w',encoding='utf-8').write(chr(10).join(words))
    print(name,len(lines),'lignes',len(words),'mots distincts',flush=True)
for name in ('A','AU'):
    for n in (3,4,5):
        arpa=f'{O}/{name}_{n}.arpa'
        subprocess.run(f'{K}/lmplz -o {n} --discount_fallback -S 4G -T {O} < {O}/{name}.txt > {arpa}',shell=True,check=True,stderr=subprocess.DEVNULL)
        subprocess.run(f'{K}/build_binary trie {arpa} {O}/{name}_{n}.bin',shell=True,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        os.remove(arpa)
        print(name,n,'%.1f Mo'%(os.path.getsize(f'{O}/{name}_{n}.bin')/1e6),flush=True)
print('FIN')

