#!/bin/bash
# Phase 2 FonW2V : regles d'exclusion JML existantes et colonnes des CSV (lecture seule, aucun texte de transcription affiche).
cd /workspace/zindi
echo =====UNT_OVERLAP_EXCLUSIONS
grep -n -E 'locuteur|speaker|valid|exclu|SEUIL|duree|keep' scripts/jml_unt_overlap.py | head -40
echo =====JML_OVERLAP
for f in scripts/jml_overlap.py scripts/jml_test_overlap.py; do echo "## $f"; head -4 $f; grep -n -E 'locuteur|speaker|valid|exclu|SEUIL|keep|out' $f | head -25; done
ls diag_jml | grep -i -E 'overlap|exclu'; find . -maxdepth 2 -name '*overlap*.json' | head
echo =====COLONNES
for f in /workspace/ext/jml/transcribed.csv /workspace/ext/jml/untranscribed.csv data/Train_reliable.csv data/Train_uncertain.csv data/Train_religious.csv data/Test.csv val_check.csv; do python3 -I -c 'import csv,sys;r=csv.DictReader(open(sys.argv[1],encoding="utf-8-sig"));n=0
for x in r: n+=1
print(sys.argv[1],"colonnes",r.fieldnames,"lignes",n)' $f; done
python3 -I - <<'PY'
import csv,collections
T=list(csv.DictReader(open('/workspace/ext/jml/transcribed.csv',encoding='utf-8-sig')))
U=list(csv.DictReader(open('/workspace/ext/jml/untranscribed.csv',encoding='utf-8-sig')))
for name,R in (('transcribed',T),('untranscribed',U)):
    for k in R[0].keys():
        if k.lower() in ('transcription','text','sentence'): continue
        c=collections.Counter(r[k] for r in R)
        if len(c)<=12: print(name,k,dict(c))
        else: print(name,k,'valeurs_distinctes',len(c))
E={r['id'] for r in csv.DictReader(open('/workspace/zindi/diag_jml/jml_extra.csv',encoding='utf-8-sig'))}
print('transcribed_absents_de_jml_extra',sum(1 for r in T if r.get('id') not in E))
PY
