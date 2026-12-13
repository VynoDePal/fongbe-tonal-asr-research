#!/bin/bash
# Relance des systemes INT8 s2000 et final du LLM factorise sur val_check.csv (6 morceaux chacun, un coeur par processus, CPU seul),
# puis analyse clip par clip. Aucun fichier existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_llmsvd/vc
[ -e $O ] && { echo DEJA_PRESENT; exit 1; }
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
[ -s system_llmsvd_int8_s2000/model_int8.pt ] && [ -s system_llmsvd_int8_final/model_int8.pt ] || { echo SYSTEMES_ABSENTS; exit 1; }
mkdir -p $O
python3 -I -c "import csv;r=list(csv.DictReader(open('val_check.csv',encoding='utf-8-sig')));f=r[0].keys()
for k in range(6):
  w=csv.DictWriter(open('$O/in_%d.csv'%k,'w',encoding='utf-8',newline=''),fieldnames=f);w.writeheader();[w.writerow(x) for x in r[k::6]]"
echo DEBUT $(date -u +%H:%M:%S)
c=0
for tag in s2000 final; do for k in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES= taskset -c $c python -I scripts/infer_llmsvd2.py --csv $O/in_$k.csv --root data --output $O/vc_${tag}_$k.csv --weights system_llmsvd_int8_$tag > $O/log_${tag}_$k.txt 2>&1 &
  c=$((c+1))
done; done
wait
for tag in s2000 final; do for k in 0 1 2 3 4 5; do [ -s $O/vc_${tag}_$k.csv ] || { echo SORTIE_ABSENTE $tag $k; tail -n 5 $O/log_${tag}_$k.txt; }; done; done
echo FIN_INFER $(date -u +%H:%M:%S)
python3 -I scripts/llmsvd_vc_analyse.py $O
echo FIN_TOUT $(date -u +%H:%M:%S)
