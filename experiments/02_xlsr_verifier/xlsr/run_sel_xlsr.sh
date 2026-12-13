#!/bin/bash
# Meme protocole que run_sel_avg70.sh (N-best avg70 deja calcule) : verificateur KD INT8 (repere) puis XLS-R prolonge.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
taskset -c 0-13 python -I scripts/sel_avg70_v.py --lp lm/val_logprobs_kd_int8.pkl --out diag_unc/selv_kd.json --dump diag_unc/selv_kd.pkl --procs 12 > logs/selv_kd.log 2>&1 || { echo KD_KO; exit 1; }
echo FIN_KD
taskset -c 0-13 python -I scripts/sel_avg70_v.py --lp lm/val_logprobs_xlsr_ext.pkl --out diag_unc/selv_xlsr.json --dump diag_unc/selv_xlsr.pkl --procs 12 > logs/selv_xlsr.log 2>&1 || { echo XLSR_KO; exit 1; }
echo FIN_TOUT
