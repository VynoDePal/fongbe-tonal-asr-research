#!/bin/bash
# Entrainement long w2v-BERT 2.0 (modele de base) + InterCTC + Self-Conditioned CTC. Relancable : reprise depuis runs/w2vsc/state.pt.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
pgrep -f train_w2vbert_sc.py > /dev/null && { echo DEJA_EN_COURS; exit 1; }
echo DEBUT_TRAIN $(date -u +%H:%M:%S)
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc.py --out runs/w2vsc --steps 50000 --enc-lr 5e-5 --head-lr 5e-4 --freeze-steps 500 --warmup 500 --max-sec 90 --ckpt-layers --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 3 --decay-steps 5000 --min-steps 15000 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --seed 20261204 --sc-taps 8,12,16,20 --sc-weight 0.3 --sc-cond 1 --resume >> logs/w2vsc.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/w2vsc.log; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|reprise' logs/w2vsc.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py runs/w2vsc/best.pt lm/val_logprobs_w2vsc.pkl > logs/dump_val_w2vsc.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2vsc.log; exit 1; }
echo FIN_TOUT $(date -u +%H:%M:%S)
