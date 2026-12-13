#!/bin/bash
# Diagnostic de l'arret premature du LLM factorise final en INT8 CPU : 4 variantes x 2 moities de val_check, un coeur physique
# par processus, CPU seul. Aucun fichier existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_llmsvd/var
[ -e $O ] && { echo DEJA_PRESENT; exit 1; }
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
for f in llmsvd_variant.py llmsvd_variant_analyse.py infer_llmsvd.py llmsvd_fast.py llmsvd_model.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s system_llmsvd_int8_final/model_int8.pt ] && [ -s runs/llmsvd_long/best.pt ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O
python3 -I -c "import csv;r=list(csv.DictReader(open('val_check.csv',encoding='utf-8-sig')));f=list(r[0].keys())
for k in range(2):
  w=csv.DictWriter(open('$O/in.%d.csv'%k,'w',encoding='utf-8',newline=''),fieldnames=f);w.writeheader();[w.writerow(x) for x in r[k::2]]"
echo DEBUT $(date -u +%H:%M:%S)
c=0
for v in fp32 int8_mineos int8_noout int8_noout_mineos; do for k in 0 1; do
  CUDA_VISIBLE_DEVICES= taskset -c $c python -I scripts/llmsvd_variant.py --variant $v --csv $O/in.$k.csv --root data --out $O/out.$v.$k.csv --stats $O/stats.$v.$k.json > $O/log.$v.$k.txt 2>&1 &
  c=$((c+1))
done; done
wait
for v in fp32 int8_mineos int8_noout int8_noout_mineos; do for k in 0 1; do grep -h FIN $O/log.$v.$k.txt || { echo ECHEC $v $k; grep -v -i warn $O/log.$v.$k.txt | tail -n 8; }; done; done
echo FIN_INFER $(date -u +%H:%M:%S)
python3 -I scripts/llmsvd_variant_analyse.py $O
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
