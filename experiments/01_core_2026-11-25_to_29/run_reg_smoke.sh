#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
python -I scripts/test_reg.py > logs/test_reg.log 2>&1
grep -q TEST_OK logs/test_reg.log || { echo TEST_KO; tail -n 30 logs/test_reg.log; exit 1; }
cat logs/test_reg.log
echo FIN_TEST
COMMON='--steps 100 --eval-steps 0,100 --ckpt-steps 100 --log-every 10 --workers 5'
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_w2v_reg.py --loss otc --out runs/w2v_otc_smoke $COMMON > logs/w2v_otc_smoke.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_w2v_reg.py --loss crctc --out runs/w2v_cr_smoke $COMMON > logs/w2v_cr_smoke.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN $R1 $R2
if [ $R2 != 0 ] && grep -q OutOfMemory logs/w2v_cr_smoke.log; then
  echo CR_OOM_REESSAI_45s
  CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_w2v_reg.py --loss crctc --max-sec 45 --out runs/w2v_cr45_smoke $COMMON > logs/w2v_cr45_smoke.log 2>&1; echo FIN_CR45 $?
fi
ARGS='--sys base=runs/w2v_ctcc2k/val_lp_0.pkl --sys ctcc_100=runs/w2v_ctcc2k/val_lp_100.pkl'
for v in otc cr cr45; do f=runs/w2v_"$v"_smoke/val_lp_100.pkl; [ -f "$f" ] && ARGS="$ARGS --sys $v=$f --pairs $v:ctcc_100 --pairs $v:base"; done
echo $ARGS
taskset -c 0-13 python -I scripts/compare_mwer.py $ARGS --out logs/reg_smoke_compare.json > logs/reg_smoke_compare.log 2>&1 || echo COMPARE_KO
grep -v -i -E 'unk token|unigrams and labels|length > 1' logs/reg_smoke_compare.log | tail -n 14
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
