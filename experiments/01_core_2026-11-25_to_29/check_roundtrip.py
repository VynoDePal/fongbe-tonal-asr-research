# Verifie que syllabify(syl2text(...)) restitue exactement les syllabes produites par la tete syllabique.
import sys, json
sys.path.insert(0,'/workspace/zindi/official'); sys.path.insert(0,'/workspace/zindi/scripts')
from syllabify import syllabify
from infer_combo import syl2text
bad=0; n=0; ex=[]
for l in open('/workspace/zindi/logs/val_syl_beams2.jsonl',encoding='utf-8'):
    h=json.loads(l)['hyp']; t=' '.join(syl2text(s) for s in h.split()); n+=1
    if syllabify(t)!=h:
        bad+=1
        if len(ex)<3: ex.append((h[:80],syllabify(t)[:80]))
print('aller-retour syllabes -> texte -> syllabify : differences',bad,'/',n)
for e in ex: print('  ',e)
