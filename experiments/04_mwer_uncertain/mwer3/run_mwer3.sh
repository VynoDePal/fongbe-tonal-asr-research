#!/bin/bash
# Etape 2 : N-best avg70 + KenLM A_5 sur les incertaines filtrees (bonus 12, marge >= 2), puis essai CTC+MWER 500 pas et controle CTC en parallele.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
LAB=diag_unc/full/sel/train_lam12_m2.csv; D=diag_unc/avg70
mkdir -p $D logs
if [ -e runs/mwer3 ] || [ -e runs/mwer3_ctrl ]; then echo RUN_EXISTE_DEJA; exit 1; fi
if [ ! -f logs/mwer3_preserve_sha256.txt ]; then sha256sum runs/w2vavg70/best.pt system_w2vavg70_full/model_int8.pt system_kd_sel/model_int8.pt sub_avg70_kdsel/submission.csv sub_w2v_kdsel/submission.csv > logs/mwer3_preserve_sha256.txt; chmod a-w runs/w2vavg70/best.pt; fi
sha256sum -c logs/mwer3_preserve_sha256.txt || { echo PRESERVATION_KO; exit 1; }
python -I scripts/test_mwer3.py > logs/test_mwer3.log 2>&1; grep -q TEST_OK logs/test_mwer3.log || { echo TEST_KO; exit 1; }
echo FIN_TEST
if [ ! -f $D/nb/nb_15.pkl ]; then
  python -I scripts/unc_dump_ids.py --ckpt runs/w2vavg70/best.pt --ids $LAB --outdir $D/lp --shards 16 --gpu 0 --workers 3 > logs/mwer3_dump0.log 2>&1 &
  P0=$!
  python -I scripts/unc_dump_ids.py --ckpt runs/w2vavg70/best.pt --ids $LAB --outdir $D/lp --shards 16 --gpu 1 --workers 3 > logs/mwer3_dump1.log 2>&1 &
  P1=$!
  taskset -c 8-15 python -I scripts/unc_nbest.py --lpdir $D/lp --outdir $D/nb --shards 16 --procs 7 --wait > logs/mwer3_nbest.log 2>&1 &
  P2=$!
  wait $P0; R0=$?; wait $P1; R1=$?
  if [ $R0 != 0 ] || [ $R1 != 0 ]; then kill $P2; echo DUMP_KO; exit 1; fi
  wait $P2 || { echo NBEST_KO; exit 1; }
fi
NBF=$(ls $D/nb/nb_*.pkl | wc -l); [ $NBF = 16 ] || { echo NBEST_INCOMPLET $NBF; exit 1; }
echo FIN_NBEST
COMMON="--steps 500 --enc-lr 3e-6 --head-lr 9e-6 --warmup 50 --decay-from 0 --log-every 25 --workers 5 --labels $LAB --nbdir $D/nb --lm-steps 500"
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_w2v_mwer3.py --out runs/mwer3 --mwer-weight 1.0 --eval-steps 100,200,300,400,500 $COMMON > logs/mwer3.log 2>&1 &
Q1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_w2v_mwer3.py --out runs/mwer3_ctrl --mwer-weight 0 --eval-steps 0,100,200,300,400,500 $COMMON > logs/mwer3_ctrl.log 2>&1 &
Q2=$!
wait $Q1; R1=$?; wait $Q2; R2=$?
echo FIN_TRAIN $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || exit 1
M="base=runs/mwer3_ctrl/val_lp_0.pkl"
for r in mwer3 mwer3_ctrl; do for s in 300 500; do f=runs/$r/val_lp_$s.pkl; [ -f $f ] && M="$M,${r}_$s=$f"; done; done
echo MODELES $M
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models $M --ref base --procs 14 --out diag_unc/eval_mwer3.json > logs/eval_mwer3.log 2>&1 || { echo EVAL_KO; exit 1; }
LAST=$(for s in 500 400 300 200 100; do [ -f runs/mwer3/val_lp_$s.pkl ] && [ -f runs/mwer3_ctrl/val_lp_$s.pkl ] && { echo $s; break; }; done)
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models ctrl=runs/mwer3_ctrl/val_lp_$LAST.pkl,mwer=runs/mwer3/val_lp_$LAST.pkl --ref ctrl --procs 14 --out diag_unc/eval_mwer3_vs_ctrl.json > logs/eval_mwer3_vs_ctrl.log 2>&1 || { echo EVAL2_KO; exit 1; }
echo COMPARAISON_PAS $LAST
sha256sum -c logs/mwer3_preserve_sha256.txt
echo FIN_TOUT
