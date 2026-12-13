#!/bin/bash
# Etape 0,5 : log-probabilites avg70 sur 2000 clips fiables d'entrainement (GPU), comptage des paires tonales ; meme mesure sur 2000 clips de validation.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_tone05
taskset -c 0-11 python -I scripts/tone_train.py --pkl lm/val_logprobs_w2vavg70.pkl --limit 2000 --out diag_tone05/val.json --procs 12 > logs/tone05_val.log 2>&1 &
PV=$!
CUDA_VISIBLE_DEVICES=0 taskset -c 12-15 python -I scripts/dump_train_avg70.py --ckpt runs/w2vavg70/best.pt --out diag_tone05/train_lp_avg70.pkl > logs/tone05_dump.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/tone05_dump.log; exit 1; }
grep FIN_DUMP logs/tone05_dump.log
wait $PV; echo FIN_VAL rc=$?
taskset -c 0-13 python -I scripts/tone_train.py --pkl diag_tone05/train_lp_avg70.pkl --out diag_tone05/train.json --procs 14 > logs/tone05_train.log 2>&1 || { echo TRAIN_KO; tail -n 20 logs/tone05_train.log; exit 1; }
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_VERIFIE
echo FIN_TOUT
