#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_xlsr.py runs/xlsr/best.pt lm/val_logprobs_xlsr.pkl > logs/dump_val_xlsr.log 2>&1 || { echo DUMP_KO; exit 1; }
echo FIN_DUMP
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models w2v=lm/val_logprobs_w2v.pkl,xlsr=lm/val_logprobs_xlsr.pkl,c1b=lm/val_logprobs_c1b.pkl,b1u=lm/val_logprobs.pkl --ref w2v --procs 14 --out diag_unc/eval_xlsr.json > logs/eval_xlsr.log 2>&1 || { echo EVAL_KO; exit 1; }
echo FIN_TOUT
