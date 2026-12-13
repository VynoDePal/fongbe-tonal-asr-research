# KenLM 5-grammes : AJ = A + phrases JML nouvelles (evaluation sur la validation), FULLJ = FULL + phrases JML (pour le test).
import os,sys,subprocess,collections
O='/workspace/zindi/lm'; K='/workspace/zindi/kenlm/build/bin'
J=[l.strip() for l in open('/workspace/zindi/diag_jml/jml_lm_lines.txt',encoding='utf-8') if l.strip()]
for name,base in (('AJ','A'),('FULLJ','FULL')):
    if os.path.exists(O+'/'+name+'_5.bin'): print('DEJA_PRESENT',name); sys.exit(1)
    lines=[l.strip() for l in open(O+'/'+base+'.txt',encoding='utf-8') if l.strip()]+J
    open(O+'/'+name+'.txt','w',encoding='utf-8').write(chr(10).join(lines)+chr(10))
    words=collections.Counter(w for l in lines for w in l.split())
    open(O+'/'+name+'.unigrams.txt','w',encoding='utf-8').write(chr(10).join(words))
    arpa=O+'/'+name+'_5.arpa'
    subprocess.run(K+'/lmplz -o 5 --discount_fallback -S 4G -T '+O+' < '+O+'/'+name+'.txt > '+arpa,shell=True,check=True,stderr=subprocess.DEVNULL)
    subprocess.run(K+'/build_binary trie '+arpa+' '+O+'/'+name+'_5.bin',shell=True,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    os.remove(arpa)
    print(name,len(lines),'lignes',len(words),'mots distincts','%.1f Mo'%(os.path.getsize(O+'/'+name+'_5.bin')/1e6),flush=True)
print('FIN_LM_JML')
