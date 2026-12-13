#!/bin/bash
# Tests unitaires SC-CTC, essai 20 pas + reprise jusqu'a 30 pas, puis entrainement long (run_w2vsc_train.sh).
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
[ -e runs/w2vsc ] && { echo DEJA_PRESENT; exit 1; }
pgrep -f python > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
python3 -I scripts/patch_dump_sc.py || { echo PATCH_KO; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/test_scctc.py > logs/test_scctc.log 2>&1 || { echo TESTS_KO; grep -vi warn logs/test_scctc.log | tail -n 30; exit 1; }
grep -E '^(trames|ecart|T[0-9]|TESTS)' logs/test_scctc.log
D="--enc-lr 5e-5 --head-lr 5e-4 --freeze-steps 5 --warmup 5 --max-sec 90 --ckpt-layers --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --seed 20261204 --sc-taps 8,12,16,20 --sc-weight 0.3 --sc-cond 1 --resume"
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc.py --out runs/w2vsc_dry --steps 20 $D > logs/w2vsc_dry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/w2vsc_dry.log; exit 1; }
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc.py --out runs/w2vsc_dry --steps 30 $D >> logs/w2vsc_dry.log 2>&1 || { echo DRY_REPRISE_KO; tail -n 30 logs/w2vsc_dry.log; exit 1; }
grep -E 'sc_taps|externes|corrigees|train |parametres|reprise|batches|pas (1|5|10|20|25|30) |EVAL|FIN' logs/w2vsc_dry.log | cut -c1-300
grep -q 'reprise pas 20' logs/w2vsc_dry.log || { echo REPRISE_ABSENTE; exit 1; }
rm -rf runs/w2vsc_dry; echo DRY_OK $(date -u +%H:%M:%S)
bash scripts/run_w2vsc_train.sh
