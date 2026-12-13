#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
python -I scripts/export_w2v.py runs/w2v/best.pt system_w2v lm/A_5.bin lm/A.unigrams.txt 0.5 0.5 > logs/export_w2v.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/export_w2v.log; exit 1; }
grep -v -i warn logs/export_w2v.log | tail -n 14
echo FIN_EXPORT
taskset -c 15 python -I scripts/check_w2v_int8.py > logs/check_w2v_int8.log 2>&1
grep -q CHECK_OK logs/check_w2v_int8.log || { echo CHECK_KO; tail -n 20 logs/check_w2v_int8.log; exit 1; }
grep -E "attention|accord|int8 " logs/check_w2v_int8.log
echo FIN_CHECK
taskset -c 0-13 python -I scripts/dump_val_w2v_int8.py lm/val_logprobs_w2v_int8.pkl 14 > logs/dump_val_w2v_int8.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2v_int8.log; exit 1; }
tail -n 1 logs/dump_val_w2v_int8.log
echo FIN_DUMP
taskset -c 0-13 python -I scripts/tune_lm_pkl.py --pkl lm/val_logprobs_w2v_int8.pkl --grid scripts/grid_w2v_q.json --full --procs 5 > logs/tune_w2v_int8.log 2>&1
python -I scripts/rank_grid_new.py logs/tune_w2v_int8.log
echo FIN_TUNE
taskset -c 15 python -I official/measure_frugality.py --weights system_w2v --command "python -I scripts/infer_w2v.py --csv {csv} --root {root} --output {output} --weights system_w2v" --csv val_check.csv --root data --report logs/frugal_w2v.json --allow-network > logs/frugal_w2v.log 2>&1
tail -n 30 logs/frugal_w2v.log
echo FIN_TOUT
