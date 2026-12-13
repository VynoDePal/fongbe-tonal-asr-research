#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
O=diag_omni; mkdir -p $O
sha256sum runs/b1u/best.pt runs/b1/best.pt runs/kd/best.pt runs/w2v/best.pt system_b1u_full/model_int8.pt system_combo_full/char/model_int8.pt system_combo_full/syl/model_int8.pt system_w2v_full/model_int8.pt sub_*/submission.csv > $O/preserve_sha256.txt && chmod a-w runs/b1u/best.pt
echo FIN_SHA
CUDA_VISIBLE_DEVICES=0 python -I scripts/audit_omni.py $O/audit_omni.json > $O/audit_omni.log 2>&1 || { echo AUDIT_KO; tail -n 20 $O/audit_omni.log; }
echo FIN_AUDIT
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_train_b1u.py runs/b1u/best.pt lm/train_logprobs_b1u.pkl > $O/dump_train_b1u.log 2>&1 &
P=$!
taskset -c 0-13 python -I scripts/tune_lm_pkl.py --pkl lm/val_logprobs.pkl --grid scripts/grid_c1b.json --procs 14 > $O/tune_b1u.log 2>&1
python -I scripts/rank_grid_new.py $O/tune_b1u.log > $O/tune_b1u_rank.txt
cat $O/tune_b1u_rank.txt
echo FIN_TUNE
wait $P || { echo DUMP_KO; exit 1; }
echo FIN_DUMP
D="taskset -c 0-13 python -I scripts/diag_mwer.py --procs 14 --outdir $O"
$D --model b1u --pkl lm/val_logprobs.pkl --split val --lm lm/A_4.bin --uni lm/A.unigrams.txt --alpha 0.8 --beta 1.0 --tag b1u_val_A4 > $O/diag_b1u_val_A4.log 2>&1
$D --model b1u --pkl lm/train_logprobs_b1u.pkl --split train --lm lm/A_4.bin --uni lm/A.unigrams.txt --alpha 0.8 --beta 1.0 --tag b1u_train_A4 > $O/diag_b1u_train_A4.log 2>&1
$D --model w2v --pkl lm/val_logprobs_w2v.pkl --split val --lm lm/A_5.bin --uni lm/A.unigrams.txt --alpha 0.5 --beta 0.5 --tag w2v_val_A5 > $O/diag_w2v_val_A5.log 2>&1
$D --model w2v --pkl lm/train_logprobs_w2v.pkl --split train --lm lm/A_5.bin --uni lm/A.unigrams.txt --alpha 0.5 --beta 0.5 --tag w2v_train_A5 > $O/diag_w2v_train_A5.log 2>&1
$D --model b1u --pkl lm/val_logprobs.pkl --split val --lm lm/A_5.bin --uni lm/A.unigrams.txt --alpha 0.5 --beta 0.5 --tag b1u_val_A5 > $O/diag_b1u_val_A5.log 2>&1
set -- $(sed -n 2p $O/tune_b1u_rank.txt)
C=$(echo $1 | cut -d_ -f1)
$D --model b1u --pkl lm/val_logprobs.pkl --split val --lm lm/$1.bin --uni lm/$C.unigrams.txt --alpha $2 --beta $3 --tag b1u_val_tuned > $O/diag_b1u_val_tuned.log 2>&1
grep -h -E "DIAG|^  [ASBC] |FIN_DIAG|Error|Traceback" $O/diag_*.log
sha256sum -c $O/preserve_sha256.txt
echo FIN_TOUT
