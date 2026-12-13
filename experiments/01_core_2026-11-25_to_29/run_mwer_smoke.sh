#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum runs/w2v/best.pt system_w2v_full/model_int8.pt sub_w2v_full/submission.csv > logs/mwer_preserve_sha256.txt && chmod a-w runs/w2v/best.pt
cat logs/mwer_preserve_sha256.txt
python -I scripts/test_mwer.py > logs/test_mwer.log 2>&1; grep -q TEST_OK logs/test_mwer.log || { echo TEST_KO; exit 1; }
echo FIN_TEST
COMMON="--steps 100 --enc-lr 2e-6 --head-lr 6e-6 --warmup 20 --eval-every 50 --eval-start --log-every 10 --save-last --workers 5"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_w2v_mwer.py --out runs/w2v_mwer_smoke --mwer-weight 1.0 $COMMON > logs/w2v_mwer_smoke.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_w2v_mwer.py --out runs/w2v_ctcc_smoke --mwer-weight 0 $COMMON > logs/w2v_ctcc_smoke.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || exit 1
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/w2v_mwer_smoke/last.pt lm/val_logprobs_w2v_mwer_smoke.pkl > logs/dump_val_mwer_smoke.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_val_logprobs_w2v.py runs/w2v_ctcc_smoke/last.pt lm/val_logprobs_w2v_ctcc_smoke.pkl > logs/dump_val_ctcc_smoke.log 2>&1 &
P2=$!
wait $P1 && wait $P2 || { echo DUMP_KO; exit 1; }
echo FIN_DUMP
for t in mwer_smoke ctcc_smoke; do echo == $t; taskset -c 0-13 python -I scripts/tune_lm_pkl.py --pkl lm/val_logprobs_w2v_$t.pkl --grid scripts/grid_w2v_smoke.json --procs 4 > logs/tune_w2v_$t.log 2>&1; python -I scripts/rank_grid_new.py logs/tune_w2v_$t.log; done
echo FIN_TOUT
