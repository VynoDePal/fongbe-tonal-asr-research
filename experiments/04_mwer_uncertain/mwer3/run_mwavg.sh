#!/bin/bash
# Moyenne avg70 (A) avec mwer3 ckpt_500 (poids A 0.7 et 0.5) et, en temoin, avec le controle CTC ckpt_500 (poids A 0.5).
# Puis log-probabilites de validation et evaluation KenLM A_5 + bootstrap (reference avg70, puis mw50 contre ct50).
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum -c logs/mwer3_preserve_sha256.txt > /dev/null || { echo PRESERVATION_KO; exit 1; }
if [ -e runs/mwavg50 ] || [ -e runs/ctavg50 ]; then echo DEJA_PRESENT; exit 1; fi
python -I scripts/avg2_w2v.py runs/w2vavg70/best.pt runs/mwer3/ckpt_500.pt 0.7,0.5 runs/mwavg > logs/mwavg.log 2>&1 || { echo AVG_KO; exit 1; }
python -I scripts/avg2_w2v.py runs/w2vavg70/best.pt runs/mwer3_ctrl/ckpt_500.pt 0.5 runs/ctavg > logs/ctavg.log 2>&1 || { echo AVG2_KO; exit 1; }
echo FIN_AVG
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/mwavg70/best.pt lm/val_logprobs_mwavg70.pkl > logs/dump_val_mwavg70.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_val_logprobs_w2v.py runs/mwavg50/best.pt lm/val_logprobs_mwavg50.pkl > logs/dump_val_mwavg50.log 2>&1 &
P2=$!
wait $P1 || { echo DUMP_KO70; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/ctavg50/best.pt lm/val_logprobs_ctavg50.pkl > logs/dump_val_ctavg50.log 2>&1 || { echo DUMP_KOCT; exit 1; }
wait $P2 || { echo DUMP_KO50; exit 1; }
echo FIN_DUMP
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models avg70=lm/val_logprobs_w2vavg70.pkl,mw70=lm/val_logprobs_mwavg70.pkl,mw50=lm/val_logprobs_mwavg50.pkl,ct50=lm/val_logprobs_ctavg50.pkl --ref avg70 --procs 14 --out diag_unc/eval_mwavg.json > logs/eval_mwavg.log 2>&1 || { echo EVAL_KO; exit 1; }
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models ct50=lm/val_logprobs_ctavg50.pkl,mw50=lm/val_logprobs_mwavg50.pkl,mw70=lm/val_logprobs_mwavg70.pkl --ref ct50 --procs 14 --out diag_unc/eval_mwavg_vs_ct.json > logs/eval_mwavg_vs_ct.log 2>&1 || { echo EVAL2_KO; exit 1; }
sha256sum -c logs/mwer3_preserve_sha256.txt
echo FIN_TOUT
