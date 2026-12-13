#!/bin/bash
# Mesure du cout CPU d'omniASR LLM 300M v2 factorise (poids factices) : 4 groupes en parallele sur des coeurs physiques distincts.
cd /workspace/zindi
set -u
O=diag_llmsvd
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
[ -s model/xls-r-300m/config.json ] && [ -s model/omniASR_tokenizer_written_v2.model ] && [ -s val_check.csv ] || { echo ENTREES_ABSENTES; exit 1; }
head -1 val_check.csv
test ! -e $O/cost.jsonl || { echo DEJA_PRESENT; exit 1; }
mkdir -p $O logs
C=($(lscpu -p=CPU,CORE | grep -v '^#' | awk -F, '!s[$2]++{print $1}'))
echo COEURS_PHYSIQUES "${C[*]}"
run() { taskset -c $1 python -I scripts/llmsvd_cost.py --configs $2 --clips 16 --out $O/cost.jsonl > logs/llmsvd_cost_$3.log 2>&1; echo CODE_$3 $?; }
echo DEBUT $(date -u +%H:%M:%S)
run ${C[1]} 1.0:12:1 g1 &
run ${C[2]} 0.5:12:1,0.3:12:1 g2 &
run ${C[3]} 0.2:12:1,0.15:12:1,0.1:12:1 g3 &
run ${C[4]} 0.3:12:2,0.2:12:2,0.3:6:1 g4 &
wait
grep -h -E '^(ENCODEUR|CONFIG)' logs/llmsvd_cost_g*.log
for g in g1 g2 g3 g4; do grep -v -i warn logs/llmsvd_cost_$g.log | grep -q FIN || { echo ECHEC $g; grep -v -i warn logs/llmsvd_cost_$g.log | tail -n 15; }; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
