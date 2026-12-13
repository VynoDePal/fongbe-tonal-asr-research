#!/bin/bash
cd /workspace/zindi
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_1b.py runs/c1b/best.pt lm/val_logprobs_c1b.pkl || exit 1
echo FIN_DUMP
taskset -c 0-13 python -I scripts/tune_lm_pkl.py --pkl lm/val_logprobs_c1b.pkl --grid scripts/grid_c1b.json --procs 14 > logs/tune_c1b.log 2>&1
python -I scripts/rank_grid_new.py logs/tune_c1b.log
echo FIN_TOUT
