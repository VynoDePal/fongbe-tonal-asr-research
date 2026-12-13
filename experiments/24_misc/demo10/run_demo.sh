#!/bin/bash
# Demonstration : inference de jml_sc2_xsel (w2vsc2 INT8 + verification XLS-R) sur 10 clips de validation (7 generaux, 3 religieux JDG),
# KenLM AJ_5 (sans les phrases de validation) au lieu de FULLJ_5. Fichiers d'origine en lecture seule.
set -eu
cd /workspace/zindi
D=demo_infer; [ -e $D ] && { echo DEJA_PRESENT; exit 1; }
mkdir -p $D/sys
for f in config.json model_int8.pt vocab.json preprocessor_config.json; do ln system_w2vsc2_full/$f $D/sys/$f; done
cp lm/AJ_5.bin $D/sys/lm.bin; cp lm/AJ.unigrams.txt $D/sys/unigrams.txt
echo '{"kenlm": "lm.bin", "unigrams": "unigrams.txt", "alpha": 0.5, "beta": 0.5, "beam": 32}' > $D/sys/lm.json
python3 -I - <<'PY'
import csv,random
S='/workspace/zindi/data'
rel=[r for r in csv.DictReader(open(S+'/Train_reliable.csv',encoding='utf-8-sig')) if r['recommended_validation']=='1' and 3<=float(r['duration'])<=15]
bib=[r for r in csv.DictReader(open(S+'/Train_religious.csv',encoding='utf-8-sig')) if r['book']=='JDG' and 3<=float(r['duration'])<=15]
rg=random.Random(20261204)
sel=[('general',r) for r in rg.sample(rel,7)]+[('religieux',r) for r in rg.sample(bib,3)]
with open('demo_infer/in.csv','w',encoding='utf-8',newline='') as f:
    w=csv.writer(f); w.writerow(['id','audio_path','groupe','duree','reference'])
    for g,r in sel: w.writerow([r['id'],r['audio_path'],g,r['duration'],r['transcription']])
print('CLIPS',len(sel),'AUDIO_S',round(sum(float(r['duration']) for _,r in sel),1))
PY
T0=$(date +%s)
taskset -c 3 python -I scripts/infer_selx_sc.py --csv $D/in.csv --root data --output $D/out.csv --base-output $D/base.csv --weights $D/sys --kd system_xlsr_selSC2 --stats $D/stats.json > $D/log.txt 2>&1 || { echo INFER_KO; tail -n 20 $D/log.txt; exit 1; }
echo DUREE_S $(( $(date +%s) - T0 ))
python3 -I - <<'PY'
import csv,sys
sys.path.insert(0,'/workspace/zindi/official')
from score import measure
D='/workspace/zindi/demo_infer'
inp=list(csv.DictReader(open(D+'/in.csv',encoding='utf-8')))
out={r['id']:r['transcription'] for r in csv.DictReader(open(D+'/out.csv',encoding='utf-8'))}
base={r['id']:r['transcription'] for r in csv.DictReader(open(D+'/base.csv',encoding='utf-8'))}
for k,r in enumerate(inp,1):
    h=out[r['id']]; b=base[r['id']]
    s=float(measure([(r['reference'],h)])['score'])
    print('CLIP',k,r['id'],r['groupe'],r['duree'],'score %.3f'%s,'xlsr_modifie',int(h!=b))
    print('  REF',r['reference'])
    print('  HYP',h)
    if h!=b: print('  AVANT_XLSR',b)
g=measure([(r['reference'],out[r['id']]) for r in inp])
print('GLOBAL',{k:round(float(v),4) for k,v in g.items() if k in ('score','TSER','TER_conditional')})
print('STATS',open(D+'/stats.json').read())
PY
sha256sum -c system_w2vsc2_full.sha256
echo FIN
