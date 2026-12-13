#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
O=diag_layers; mkdir -p $O
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
LAY=8,12,16,18,20,21,22,23,24
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_layers_w2v.py val lm/layers_val_w2v.pkl $LAY > $O/dump_val.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_layers_w2v.py train lm/layers_train_w2v.pkl $LAY > $O/dump_train.log 2>&1 &
P2=$!
wait $P1 || { echo DUMP_VAL_KO; tail -n 20 $O/dump_val.log; exit 1; }
wait $P2 || echo DUMP_TRAIN_KO
grep -h -E 'FIN|hidden' $O/dump_val.log $O/dump_train.log
echo FIN_DUMP
taskset -c 0-13 python -I scripts/layer_scan.py --pkl lm/layers_val_w2v.pkl --split val --tag val --outdir $O --write-top 3 > $O/scan_val.log 2>&1 || { echo SCAN_KO; tail -n 20 $O/scan_val.log; exit 1; }
grep -v -i -E 'unk token|unigrams and labels|length > 1' $O/scan_val.log | tail -n 30
taskset -c 0-13 python -I scripts/layer_scan.py --pkl lm/layers_train_w2v.pkl --split train --tag train --outdir $O --auc-only > $O/scan_train.log 2>&1 || echo SCAN_TRAIN_KO
grep -E 'AUC|FIN' $O/scan_train.log
echo FIN_SCAN
ARGS="--sys base=$O/full_L24.pkl"
for f in $O/full_*.pkl; do n=$(basename $f .pkl | sed 's/^full_//'); [ "$n" = L24 ] && continue; ARGS="$ARGS --sys $n=$f --pairs $n:base"; done
echo $ARGS
taskset -c 0-13 python -I scripts/compare_mwer.py $ARGS --out $O/compare_layers.json > $O/compare_layers.log 2>&1 || { echo COMPARE_KO; tail -n 20 $O/compare_layers.log; }
grep -v -i -E 'unk token|unigrams and labels|length > 1' $O/compare_layers.log | tail -n 20
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
