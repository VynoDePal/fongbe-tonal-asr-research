# Copies nettoyees pour la publication : chemins internes retires, aucun fichier source modifie.
import json
Z='/workspace/zindi'; A='/workspace/hfpub/fongbe-tonal-asr-union'
c=json.load(open(Z+'/system_fwu_wcl/config.json')); c.pop('source',None)
json.dump(c,open(A+'/fonw2v/config.json','w'),indent=1)
s=json.load(open(Z+'/system_fwu_wcl/sel.json')); s.pop('source',None)
json.dump(s,open(A+'/fonw2v/sel.json','w'),indent=1)
w=json.load(open(Z+'/system_w2vclean_full/config.json')); w['_name_or_path']='facebook/w2v-bert-2.0'
json.dump(w,open(A+'/w2vclean/config.json','w'),indent=2)
p=A+'/src/fw_int8.py'; t=open(p).read()
t=t.replace("for _p in ('/workspace/zindi/scripts',HERE):","for _p in (HERE,):").replace('/workspace/zindi/scripts/xlsr_int8.py','xlsr_int8.py')
open(p,'w').write(t)
print('REECRITURE_OK')
