# Variantes KenLM 5-grammes sans textes de validation : LAJU = AJ + etiquettes corrigees des incertaines (train_lam12_m2.csv),
# LAJUP = LAJU + pseudo-etiquettes JML a3h (formule A, marge >= 2). Les phrases ajoutees identiques a une phrase de validation sont retirees.
# AJ (temoin) n'est pas modifie. Estime la taille du systeme complet (w2v-BERT INT8 + XLS-R INT8 + KenLM + unigrammes).
import csv,sys,os,subprocess,collections
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from syllabify import tonal_target
O=S+'/lm'; K=S+'/kenlm/build/bin'
norm=lambda t:' '.join(tonal_target(t or '').split())
def rows(f): return list(csv.DictReader(open(f,encoding='utf-8-sig')))
rel=rows(S+'/data/Train_reliable.csv'); bib=rows(S+'/data/Train_religious.csv')
VAL={norm(r['transcription']) for r in rel if r['recommended_validation']=='1'}|{norm(r['transcription']) for r in bib if r['book']=='JDG'}
VAL.discard('')
AJ=[l.strip() for l in open(O+'/AJ.txt',encoding='utf-8') if l.strip()]
print('AJ',len(AJ),'lignes_identiques_validation',sum(1 for l in AJ if l in VAL),flush=True)
def load(f,name):
    L=[norm(r['transcription']) for r in rows(f)]; L=[l for l in L if l]
    k=[l for l in L if l not in VAL]
    print(name,'lignes',len(L),'retirees_validation',len(L)-len(k),'distinctes_nouvelles_vs_AJ',len(set(k)-set(AJ)),flush=True)
    return k
U=load(S+'/diag_unc/full/sel/train_lam12_m2.csv','incertaines')
P=load(S+'/diag_jmlpl3h/sel_A/labels_m2.csv','pseudo_jml')
BASE=585376602+354540903+2831
for name,lines in (('LAJU',AJ+U),('LAJUP',AJ+U+P)):
    assert not os.path.exists(O+'/'+name+'_5.bin'),'existe '+name
    open(O+'/'+name+'.txt','w',encoding='utf-8').write(chr(10).join(lines)+chr(10))
    words=collections.Counter(w for l in lines for w in l.split())
    open(O+'/'+name+'.unigrams.txt','w',encoding='utf-8').write(chr(10).join(words))
    arpa=O+'/'+name+'_5.arpa'
    subprocess.run(K+'/lmplz -o 5 --discount_fallback -S 4G -T '+O+' < '+O+'/'+name+'.txt > '+arpa,shell=True,check=True,stderr=subprocess.DEVNULL)
    subprocess.run(K+'/build_binary trie '+arpa+' '+O+'/'+name+'_5.bin',shell=True,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    os.remove(arpa)
    b=os.path.getsize(O+'/'+name+'_5.bin'); u=os.path.getsize(O+'/'+name+'.unigrams.txt')
    print(name,len(lines),'lignes',len(words),'mots distincts','lm %.1f Mo'%(b/1e6),'systeme_estime %.1f Mo'%((BASE+b+u)/1e6),flush=True)
b=os.path.getsize(O+'/AJ_5.bin'); u=os.path.getsize(O+'/AJ.unigrams.txt'); print('AJ lm %.1f Mo'%(b/1e6),'systeme_estime %.1f Mo'%((BASE+b+u)/1e6),flush=True)
print('FIN_BUILD',flush=True)
