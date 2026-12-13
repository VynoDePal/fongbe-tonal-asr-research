#!/bin/bash
# DPO tonal sur avg70 et controle CTC : paires de validation, essai 20 pas, log-probabilites d'entrainement (2 GPU), paires d'entrainement,
# 2000 pas D et C en parallele avec suivi des paires tous les 250 pas, KenLM A_5 + bootstrap, systeme A (verification XLS-R INT8) + bootstrap.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p diag_dpo
for d in runs/dpo_D runs/dpo_C; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
sha256sum runs/w2vavg70/best.pt lm/val_logprobs_w2vavg70.pkl lm/val_logprobs_xlsr_ext_int8.pkl diag_unc/selv_xlsr8.pkl diag_wnb/nb_1000.pkl diag_wnb/nb_all.pkl > diag_dpo/inputs_sha.txt
echo SHA_ENTREES_ENREGISTREES
taskset -c 0-13 python -I scripts/dpo_pairs.py --pkl lm/val_logprobs_w2vavg70.pkl --out diag_dpo/pairs_val.pkl --procs 14 > logs/dpo_pairs_val.log 2>&1 || { echo PAIRES_VAL_KO; tail -n 20 logs/dpo_pairs_val.log; exit 1; }
grep -E '^(STATS|FIN_PAIRES)' logs/dpo_pairs_val.log | cut -c1-2500
TAG=$(date +%H%M%S)
DRY='--pairs diag_dpo/pairs_val.pkl --steps 20 --warmup 5 --decay-from 10 --eval-steps 0,20 --ckpt-steps none --log-every 5 --eval-limit 48 --train-sample 32 --dump-limit 40 --workers 2'
CUDA_VISIBLE_DEVICES=0 taskset -c 12,13 python -I scripts/train_dpo.py --mode D --out runs/ddry_D_$TAG $DRY > logs/ddry_D.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 14,15 python -I scripts/train_dpo.py --mode C --out runs/ddry_C_$TAG $DRY > logs/ddry_C.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 = 0 ] && [ $R2 = 0 ] || { echo DRY_KO $R1 $R2; tail -n 25 logs/ddry_D.log logs/ddry_C.log; exit 1; }
grep -h -e 'controle' -e 'EVAL pas' -e 'pas 20 ' -e FIN_DUMP logs/ddry_D.log logs/ddry_C.log | cut -c1-700
echo ESSAI_BOUT_EN_BOUT_OK
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/dump_train_lp.py --ckpt runs/w2vavg70/best.pt --shard 0 --nshard 2 --out diag_dpo/train_lp_0.pkl > logs/dpo_dump0.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/dump_train_lp.py --ckpt runs/w2vavg70/best.pt --shard 1 --nshard 2 --out diag_dpo/train_lp_1.pkl > logs/dpo_dump1.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 = 0 ] && [ $R2 = 0 ] || { echo DUMP_KO $R1 $R2; tail -n 20 logs/dpo_dump0.log logs/dpo_dump1.log; exit 1; }
grep -h FIN_DUMP logs/dpo_dump0.log logs/dpo_dump1.log
taskset -c 0-13 python -I scripts/dpo_pairs.py --pkl diag_dpo/train_lp_0.pkl diag_dpo/train_lp_1.pkl --out diag_dpo/pairs_train.pkl --procs 14 > logs/dpo_pairs_train.log 2>&1 || { echo PAIRES_TRAIN_KO; tail -n 20 logs/dpo_pairs_train.log; exit 1; }
grep -E '^(STATS|FIN_PAIRES)' logs/dpo_pairs_train.log | cut -c1-2500
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_dpo.py --mode D --out runs/dpo_D > logs/dpo_D.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_dpo.py --mode C --out runs/dpo_C > logs/dpo_C.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || { tail -n 25 logs/dpo_D.log logs/dpo_C.log; exit 1; }
grep -h FIN_TRAIN logs/dpo_D.log logs/dpo_C.log
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models avg70=lm/val_logprobs_w2vavg70.pkl,dpo=runs/dpo_D/val_lp.pkl,ctrl=runs/dpo_C/val_lp.pkl --ref avg70 --procs 14 --out diag_dpo/eval_lm.json > logs/dpo_eval_lm.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/dpo_eval_lm.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/dpo_eval_lm.log
for T in D C; do
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl runs/dpo_$T/val_lp.pkl --all --beams 32 --K 16 --procs 14 --out diag_dpo/nb_$T.pkl > logs/dpo_nb_$T.log 2>&1 || { echo NB_KO $T; tail -n 20 logs/dpo_nb_$T.log; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_dpo/nb_$T.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out diag_dpo/sel_$T.json --dump diag_dpo/sel_$T.pkl --procs 12 > logs/dpo_sel_$T.log 2>&1 || { echo SEL_KO $T; tail -n 20 logs/dpo_sel_$T.log; exit 1; }
done
python -I scripts/cmp_align.py diag_unc/selv_xlsr8.pkl diag_dpo/sel_D.pkl diag_dpo/cmp_D_vs_A.json > logs/dpo_cmp_D.log 2>&1
python -I scripts/cmp_align.py diag_unc/selv_xlsr8.pkl diag_dpo/sel_C.pkl diag_dpo/cmp_C_vs_A.json > logs/dpo_cmp_C.log 2>&1
python -I scripts/cmp_align.py diag_dpo/sel_C.pkl diag_dpo/sel_D.pkl diag_dpo/cmp_D_vs_C.json > logs/dpo_cmp_DC.log 2>&1
grep -h RESUME logs/dpo_cmp_D.log logs/dpo_cmp_C.log logs/dpo_cmp_DC.log | cut -c1-2500
sha256sum -c diag_dpo/inputs_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
