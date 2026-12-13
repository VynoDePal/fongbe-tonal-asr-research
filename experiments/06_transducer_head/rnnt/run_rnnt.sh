#!/bin/bash
# Essai hybride CTC + transducteur sur avg70 : tests unitaires, essai de bout en bout (20 pas), attente de la fin de la transcription du test,
# 2000 pas A (CTC seul) et B (CTC + RNN-T) en parallele, evaluation KenLM A_5 + bootstrap des sorties CTC, analyse du transducteur.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_rnnt
for d in runs/rnnt_A runs/rnnt_B; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
sha256sum runs/w2vavg70/best.pt diag_wnb/nb_all_avg70.pkl diag_wnb/nb_1000.pkl lm/val_logprobs_w2vavg70.pkl lm/val_logprobs_xlsr_ext_int8.pkl > diag_rnnt/inputs_sha.txt
echo SHA_ENTREES_ENREGISTREES
CUDA_VISIBLE_DEVICES=1 taskset -c 14,15 python -I scripts/test_rnnt.py > logs/rnnt_tests.log 2>&1 || { echo TESTS_KO; tail -n 30 logs/rnnt_tests.log; exit 1; }
grep -E '^TEST|FIN_TESTS' logs/rnnt_tests.log
TAG=$(date +%H%M%S); DA=runs/rdry_A_$TAG; DB=runs/rdry_B_$TAG
DRY='--steps 20 --warmup 5 --decay-from 10 --eval-steps 0,20 --ckpt-steps none --log-every 5 --gstat-every 5 --rnnt-detach-steps 10 --eval-limit 32 --dump-limit 40 --first-long --workers 2'
CUDA_VISIBLE_DEVICES=0 taskset -c 14,15 python -I scripts/train_rnnt.py --mode A --out $DA $DRY > logs/rdry_A.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 14,15 python -I scripts/train_rnnt.py --mode B --out $DB $DRY > logs/rdry_B.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 = 0 ] && [ $R2 = 0 ] || { echo DRY_KO $R1 $R2; tail -n 25 logs/rdry_A.log logs/rdry_B.log; exit 1; }
grep -h -e 'controle gel' -e 'EVAL pas' -e 'gradients pas' -e 'pas 20 ' -e 'statistique' -e FIN_DUMP logs/rdry_A.log logs/rdry_B.log | cut -c1-320
taskset -c 14,15 python -I scripts/analyze_rnnt.py --runA $DA --runB $DB --out diag_rnnt/dry.json --procs 2 > logs/rdry_analyse.log 2>&1 || { echo DRY_ANA_KO; tail -n 25 logs/rdry_analyse.log; exit 1; }
grep -E '^clips|FIN_ANALYSE' logs/rdry_analyse.log
echo ESSAI_BOUT_EN_BOUT_OK
while pgrep -f infer_selx > /dev/null; do sleep 30; done
echo TRANSCRIPTION_TEST_TERMINEE $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_rnnt.py --mode A --out runs/rnnt_A > logs/rnnt_A.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_rnnt.py --mode B --out runs/rnnt_B > logs/rnnt_B.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || { tail -n 25 logs/rnnt_A.log logs/rnnt_B.log; exit 1; }
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models avg70=lm/val_logprobs_w2vavg70.pkl,ctcA=runs/rnnt_A/val_lp.pkl,ctcB=runs/rnnt_B/val_lp.pkl --ref avg70 --procs 14 --out diag_rnnt/eval_ctc.json > logs/rnnt_eval_ctc.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/rnnt_eval_ctc.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/rnnt_eval_ctc.log
taskset -c 0-13 python -I scripts/analyze_rnnt.py --runA runs/rnnt_A --runB runs/rnnt_B --out diag_rnnt/rnnt_analyse.json --procs 12 > logs/rnnt_analyse.log 2>&1 || { echo ANA_KO; tail -n 30 logs/rnnt_analyse.log; exit 1; }
grep -E '^(clips|GLOUTON|PRODUCTION|SYSTEME_A|CHOIX|COURBES|FIN_ANALYSE)' logs/rnnt_analyse.log | cut -c1-900
sha256sum -c diag_rnnt/inputs_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
