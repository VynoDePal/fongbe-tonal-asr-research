#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
B=diag_layers_omni; mkdir -p $B/b1u $B/kd
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
LAY=8,12,16,18,20,21,22,23,24
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_layers_omni.py runs/b1u/best.pt val lm/layers_val_b1u.pkl $LAY > $B/b1u/dump_val.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_layers_omni.py runs/kd/best.pt val lm/layers_val_kd.pkl $LAY > $B/kd/dump_val.log 2>&1 &
P2=$!
wait $P1 || { echo DUMP_VAL_B1U_KO; tail -n 20 $B/b1u/dump_val.log; exit 1; }
wait $P2 || { echo DUMP_VAL_KD_KO; tail -n 20 $B/kd/dump_val.log; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_layers_omni.py runs/b1u/best.pt train lm/layers_train_b1u.pkl $LAY > $B/b1u/dump_train.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_layers_omni.py runs/kd/best.pt train lm/layers_train_kd.pkl $LAY > $B/kd/dump_train.log 2>&1 &
P2=$!
wait $P1 || echo DUMP_TRAIN_B1U_KO; wait $P2 || echo DUMP_TRAIN_KD_KO
grep -h -E 'FIN|couches' $B/*/dump_*.log
echo FIN_DUMP
KL='--lm lm/A_4.bin --uni lm/A.unigrams.txt --alphas 0.5,0.8,1.0 --beta 1.0 --nbest-alpha 0.8'
for M in b1u kd; do
  O=$B/$M
  [ -f lm/layers_val_$M.pkl ] || continue
  taskset -c 0-13 python -I scripts/layer_scan.py --pkl lm/layers_val_$M.pkl --split val --tag val --outdir $O --write-top 3 $KL > $O/scan_val.log 2>&1 || { echo SCAN_KO $M; tail -n 20 $O/scan_val.log; continue; }
  echo == SCAN $M; grep -v -i -E 'unk token|unigrams and labels|length > 1' $O/scan_val.log | tail -n 22
  [ -f lm/layers_train_$M.pkl ] && { taskset -c 0-13 python -I scripts/layer_scan.py --pkl lm/layers_train_$M.pkl --split train --tag train --outdir $O --auc-only $KL > $O/scan_train.log 2>&1 || echo SCAN_TRAIN_KO $M; grep -E 'AUC|FIN' $O/scan_train.log; }
  ARGS="--sys base=$O/full_L24.pkl"
  for f in $O/full_*.pkl; do n=$(basename $f .pkl | sed 's/^full_//'); [ "$n" = L24 ] && continue; ARGS="$ARGS --sys $n=$f --pairs $n:base"; done
  echo $ARGS
  taskset -c 0-13 python -I scripts/compare_mwer.py $ARGS --fixed A_4,0.8,1.0 --alphas 0.5,0.6,0.8,1.0 --out $O/compare_layers.json > $O/compare_layers.log 2>&1 || { echo COMPARE_KO $M; tail -n 20 $O/compare_layers.log; }
  echo == COMPARE $M; grep -v -i -E 'unk token|unigrams and labels|length > 1' $O/compare_layers.log | tail -n 12
done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
