#!/bin/bash
# Mesure de frugalite reelle (INT8, CPU, 1 coeur) du LLM factorise : attend que l'entrainement ait evalue le pas PAS (0 = immediat),
# exporte best.pt en INT8 (controle FP32/INT8/rechargement sur 3 clips), essai sur 5 clips puis script officiel sur val_check.csv.
# Usage : run_llmsvd_frug.sh CPUS COEUR PAS ETIQUETTE
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
CPUS=$1; CORE=$2; STEP=$3; TAG=$4
O=diag_llmsvd; RUN=runs/llmsvd_long; SYS=system_llmsvd_int8_$TAG
[ -e $SYS ] && { echo DEJA_PRESENT $SYS; exit 1; }
echo ATTENTE pas $STEP $(date -u +%H:%M:%S)
OK=1
if [ $STEP -gt 0 ]; then
  OK=0
  for i in $(seq 3000); do
    if [ -s $RUN/metrics.jsonl ] && python3 -I -c "import json,sys;s=[json.loads(l)['step'] for l in open(sys.argv[1]) if l.strip()];sys.exit(0 if s and max(s)>=int(sys.argv[2]) else 1)" $RUN/metrics.jsonl $STEP; then OK=1; break; fi
    if [ $i -gt 30 ] && ! ps -eo args | grep -q '[t]rain_llmsvd_long'; then echo ENTRAINEMENT_ARRETE_AVANT_LE_PAS; exit 1; fi
    sleep 60
  done
fi
[ $OK -eq 1 ] || { echo DELAI_DEPASSE; exit 1; }
for i in $(seq 60); do [ -e $RUN/best.pt.tmp ] || break; sleep 5; done; sleep 20
[ -s $RUN/best.pt ] || { echo BEST_ABSENT; exit 1; }
echo EXPORT $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES= EXPORT_THREADS=2 taskset -c $CPUS python -I scripts/export_llmsvd.py $RUN/best.pt $SYS > logs/llmsvd_export_$TAG.log 2>&1 || { echo EXPORT_KO; grep -v -i warn logs/llmsvd_export_$TAG.log | tail -n 30; exit 1; }
grep -E '^(EXPORT|REF|FP32|INT8|ACCORD|TAILLE)' logs/llmsvd_export_$TAG.log | cut -c1-400
head -n 6 val_check.csv > $O/frug_smoke_$TAG.csv
CUDA_VISIBLE_DEVICES= taskset -c $CORE python -I scripts/infer_llmsvd.py --csv $O/frug_smoke_$TAG.csv --root data --output $O/frug_smoke_out_$TAG.csv --weights $SYS --stats $O/frug_smoke_stats_$TAG.json > logs/llmsvd_smoke_$TAG.log 2>&1 || { echo SMOKE_KO; grep -v -i warn logs/llmsvd_smoke_$TAG.log | tail -n 20; exit 1; }
echo SMOKE $(cat $O/frug_smoke_stats_$TAG.json)
echo MESURE_OFFICIELLE $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES= taskset -c $CORE python -I official/measure_frugality.py --weights $SYS --command "python -I scripts/infer_llmsvd.py --csv {csv} --root {root} --output {output} --weights $SYS" --csv val_check.csv --root data --report $O/frugal_$TAG.json --allow-network > logs/llmsvd_frugal_$TAG.log 2>&1; echo CODE_MESURE $?
python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print('MESURE',sys.argv[2],json.dumps(dict(taille_Mo=round(d['size_bytes']/1e6,1),RTF=d['RTF'],memoire_Go=round(d['peak_memory_bytes']/1e9,3),temps_s=d['time_s'],verdict=d['verdict'],score=d.get('score'),retour=d['return_code'])))" $O/frugal_$TAG.json $TAG || { echo RAPPORT_ABSENT; grep -v -i warn logs/llmsvd_frugal_$TAG.log | tail -n 20; }
echo FIN_FRUG $TAG $(date -u +%H:%M:%S)
