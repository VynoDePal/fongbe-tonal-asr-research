#!/bin/bash
# Moyenne w2v (runs/w2v/best.pt) et w2vc12, poids w2v 0.7 / 0.5 / 0.3, puis log-probabilites de validation et evaluation KenLM A_5.
cd /workspace/zindi
python -I scripts/avg_w2v.py runs/w2v/best.pt runs/w2vc12/best.pt 0.7,0.5,0.3 runs/w2vavg > logs/avg_w2v.log 2>&1 || { echo AVG_KO; exit 1; }
echo FIN_AVG
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/w2vavg50/best.pt lm/val_logprobs_w2vavg50.pkl > logs/dump_val_w2vavg50.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_val_logprobs_w2v.py runs/w2vavg70/best.pt lm/val_logprobs_w2vavg70.pkl > logs/dump_val_w2vavg70.log 2>&1 &
P2=$!
wait $P1 || { echo DUMP_KO50; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/w2vavg30/best.pt lm/val_logprobs_w2vavg30.pkl > logs/dump_val_w2vavg30.log 2>&1 || { echo DUMP_KO30; exit 1; }
wait $P2 || { echo DUMP_KO70; exit 1; }
echo FIN_DUMP
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models w2v=lm/val_logprobs_w2v.pkl,w2vc12=lm/val_logprobs_w2vc12.pkl,avg70=lm/val_logprobs_w2vavg70.pkl,avg50=lm/val_logprobs_w2vavg50.pkl,avg30=lm/val_logprobs_w2vavg30.pkl --ref w2v --procs 14 --out diag_unc/eval_w2vavg.json > logs/eval_w2vavg.log 2>&1 || { echo EVAL_KO; exit 1; }
echo FIN_TOUT
