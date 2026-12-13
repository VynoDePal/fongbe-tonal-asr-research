#!/bin/bash
cd /workspace/zindi
CUDA_VISIBLE_DEVICES=0 taskset -c 14,15 python -I scripts/dump_train_w2v.py runs/w2v/best.pt lm/train_logprobs_w2v.pkl > logs/dump_train_w2v.log 2>&1 &
P=$!
taskset -c 0-13 python -I scripts/oracle_nbest.py --pkl lm/val_logprobs_w2v_int8.pkl --lm lm/A_5.bin --uni lm/A.unigrams.txt --alpha 0.5 --beta 0.5 --tag val_lm > logs/oracle_val_lm.log 2>&1
echo FIN_VAL_LM
taskset -c 0-13 python -I scripts/oracle_nbest.py --pkl lm/val_logprobs_w2v_int8.pkl --lm none --tag val_nolm > logs/oracle_val_nolm.log 2>&1
echo FIN_VAL_NOLM
wait $P || { echo DUMP_KO; exit 1; }
echo FIN_DUMP_TRAIN
taskset -c 0-13 python -I scripts/oracle_nbest.py --pkl lm/train_logprobs_w2v.pkl --lm none --tag train_nolm > logs/oracle_train_nolm.log 2>&1
echo FIN_TOUT
