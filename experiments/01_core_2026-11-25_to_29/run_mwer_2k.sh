#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum -c logs/mwer_preserve_sha256.txt || { echo PRESERVATION_KO; exit 1; }
python -I scripts/test_mwer.py > logs/test_mwer2.log 2>&1; grep -q TEST_OK logs/test_mwer2.log || { echo TEST_KO; exit 1; }
echo FIN_TEST
COMMON='--steps 2000 --enc-lr 3e-6 --head-lr 9e-6 --warmup 50 --decay-from 1000 --log-every 25 --workers 5 --stop-margin 0.002 --stop-patience 2'
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_w2v_mwer2.py --out runs/w2v_mwer2k --mwer-weight 1.0 $COMMON > logs/w2v_mwer2k.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_w2v_mwer2.py --out runs/w2v_ctcc2k --mwer-weight 0 $COMMON > logs/w2v_ctcc2k.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || exit 1
ARGS='--sys base=runs/w2v_ctcc2k/val_lp_0.pkl'
for f in runs/w2v_mwer2k/ckpt_*.pt; do s=$(basename $f .pt | cut -d_ -f2); ARGS=$ARGS' --sys mwer_'$s'=runs/w2v_mwer2k/val_lp_'$s'.pkl'; done
for f in runs/w2v_ctcc2k/ckpt_*.pt; do s=$(basename $f .pt | cut -d_ -f2); ARGS=$ARGS' --sys ctcc_'$s'=runs/w2v_ctcc2k/val_lp_'$s'.pkl'; done
echo $ARGS
taskset -c 0-13 python -I scripts/compare_mwer.py $ARGS --decide --out logs/mwer2k_compare.json > logs/mwer2k_compare.log 2>&1 || { echo COMPARE_KO; tail -n 20 logs/mwer2k_compare.log; exit 1; }
echo FIN_COMPARE
DEC=$(python -I scripts/read_decision.py logs/mwer2k_compare.json)
echo DECISION $DEC
set -- $DEC
if [ x$1 = xTrue ]; then
  S=$2; LM=$3; AL=$4; BE=$5; C=$(echo $LM | cut -d_ -f1)
  python -I scripts/export_w2v.py runs/w2v_mwer2k/ckpt_$S.pt system_w2v_mwer lm/$LM.bin lm/$C.unigrams.txt $AL $BE > logs/export_w2v_mwer.log 2>&1 || { echo EXPORT_KO; exit 1; }
  taskset -c 0-6 python -I scripts/dump_val_int8_full.py system_w2v lm/val_lp_full_base_int8.pkl 7 > logs/dump_full_base_int8.log 2>&1 &
  Q1=$!
  taskset -c 7-13 python -I scripts/dump_val_int8_full.py system_w2v_mwer lm/val_lp_full_mwer_int8.pkl 7 > logs/dump_full_mwer_int8.log 2>&1 &
  Q2=$!
  wait $Q1 && wait $Q2 || { echo DUMP_INT8_KO; exit 1; }
  taskset -c 0-13 python -I scripts/compare_mwer.py --sys base_int8=lm/val_lp_full_base_int8.pkl --sys mwer_int8=lm/val_lp_full_mwer_int8.pkl --pairs mwer_int8:base_int8 --out logs/mwer2k_int8.json > logs/mwer2k_int8.log 2>&1
  echo FIN_INT8_VAL
  taskset -c 15 python -I official/measure_frugality.py --weights system_w2v_mwer --command 'python -I scripts/infer_w2v.py --csv {csv} --root {root} --output {output} --weights system_w2v_mwer' --csv val_check.csv --root data --report logs/frugal_w2v_mwer.json --allow-network > logs/frugal_w2v_mwer.log 2>&1
  echo FIN_FRUGAL
else
  echo PAS_DE_GAIN_ROBUSTE
fi
sha256sum -c logs/mwer_preserve_sha256.txt
echo FIN_TOUT
