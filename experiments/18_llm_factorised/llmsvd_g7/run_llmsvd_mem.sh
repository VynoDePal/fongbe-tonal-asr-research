#!/bin/bash
# Diagnostic et correction de la memoire du decodage INT8 du LLM factorise (system_llmsvd_int8_s2000), sur le coeur reserve a la
# mesure : 25 clips les plus longs de val_check en mode orig puis fast, comparaison des sorties, puis mesure officielle avec infer_llmsvd2.
# L'entrainement en cours n'est pas touche. Aucun fichier existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_llmsvd; SYS=system_llmsvd_int8_s2000
for f in llmsvd_fast.py infer_llmsvd2.py llmsvd_memdiag.py infer_llmsvd.py llmsvd_cpus.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s $SYS/model_int8.pt ] || { echo SYSTEME_ABSENT; exit 1; }
ps -eo args | grep -q '[m]easure_frugality' && { echo MESURE_ACTIVE; exit 1; }
for f in $O/memdiag_orig.json $O/memdiag_fast.json $O/frugal_s2000_fast.json; do [ -e $f ] && { echo DEJA_PRESENT $f; exit 1; }; done
read MEAS TRAIN CORE <<< $(python3 -I scripts/llmsvd_cpus.py)
echo COEUR $CORE DEBUT $(date -u +%H:%M:%S)
for m in orig fast; do
  CUDA_VISIBLE_DEVICES= taskset -c $CORE python -I scripts/llmsvd_memdiag.py --weights $SYS --mode $m --n 25 --out $O/memdiag_$m.json > logs/llmsvd_memdiag_$m.log 2>&1 || { echo DIAG_KO $m; grep -v -i warn logs/llmsvd_memdiag_$m.log | tail -n 20; exit 1; }
  grep -E '^(IMPORT|CHARGE|CLIP|FIN)' logs/llmsvd_memdiag_$m.log | cut -c1-300
done
python3 -I -c "import json;a=json.load(open('$O/memdiag_orig.json'));b=json.load(open('$O/memdiag_fast.json'));print('COMPARE identiques',sum(x==y for x,y in zip(a['hyp'],b['hyp'])),'/',len(a['hyp']),'pic_orig',a['pic_Go'],'pic_fast',b['pic_Go'],'rtf',a['rtf'],b['rtf'])"
echo MESURE_OFFICIELLE $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES= taskset -c $CORE python -I official/measure_frugality.py --weights $SYS --command "python -I scripts/infer_llmsvd2.py --csv {csv} --root {root} --output {output} --weights $SYS" --csv val_check.csv --root data --report $O/frugal_s2000_fast.json --allow-network > logs/llmsvd_frugal_s2000_fast.log 2>&1; echo CODE_MESURE $?
python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print('MESURE fast',json.dumps(dict(taille_Mo=round(d['size_bytes']/1e6,1),RTF=d['RTF'],memoire_Go=round(d['peak_memory_bytes']/1e9,3),verdict=d['verdict'],score=d.get('score'))))" $O/frugal_s2000_fast.json || { echo RAPPORT_ABSENT; grep -v -i warn logs/llmsvd_frugal_s2000_fast.log | tail -n 20; }
echo FIN_MEM $(date -u +%H:%M:%S)
