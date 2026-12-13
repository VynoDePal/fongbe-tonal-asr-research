#!/bin/bash
cd /workspace/zindi
while pgrep -f "[t]rain_ctc_syl.py" > /dev/null; do sleep 5; done
ls -la runs/syl3
rm -f lm/val_logprobs_syl.pkl
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_syl.py runs/syl3/best.pt lm/val_logprobs_syl3.pkl || exit 1
echo FIN_DUMP
taskset -c 0-13 python -I scripts/tune_lm_sylpure.py --pkl lm/val_logprobs_syl3.pkl --grid scripts/grid_syl3_pure.json --procs 14 > logs/tune_syl3_pure.log 2>&1
echo FIN_PURE
taskset -c 0-13 python -I scripts/tune_lm_syl.py --pkl lm/val_logprobs_syl3.pkl --grid scripts/grid_syl3_sa.json --procs 14 > logs/tune_syl3_sa.log 2>&1
echo FIN_TOUT
