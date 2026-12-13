#!/bin/bash
# N-best avg70 (log-probabilites FP32 de validation, KenLM A_5, faisceau 32 -> 16), puis reevaluation de la verification KD.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_w2vavg70.pkl --all --beams 32 --K 16 --procs 14 --out diag_wnb/nb_all_avg70.pkl > logs/wnb_prepare_avg70.log 2>&1 || { echo PREP_KO; exit 1; }
grep FIN_PREPARE logs/wnb_prepare_avg70.log
echo FIN_PREP
taskset -c 0-13 python -I scripts/sel_avg70.py --out diag_unc/sel_avg70.json --procs 12 > logs/sel_avg70.log 2>&1 || { echo SEL_KO; exit 1; }
echo FIN_TOUT
