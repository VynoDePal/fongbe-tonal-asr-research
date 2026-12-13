#!/bin/bash
# Reprise : perte RNN-T par enonce sans checkpoint (rnnt_accum), 2 demi-lots identiques pour A et B.
# Tests unitaires, essai pire cas B 60 pas sans OOM, attente de la transcription du test, 2000 pas A et B, KenLM A_5 + bootstrap, analyse.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for d in runs/rnnt_A runs/rnnt_B; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
CUDA_VISIBLE_DEVICES=1 taskset -c 14,15 python -I scripts/test_rnnt.py > logs/rnnt_tests5.log 2>&1 || { echo TESTS_KO; grep -E '^TEST|Error' logs/rnnt_tests5.log; exit 1; }
grep -E '^TEST|FIN_TESTS' logs/rnnt_tests5.log
TAG=$(date +%H%M%S); DB=runs/rdry5_B_$TAG
CUDA_VISIBLE_DEVICES=1 taskset -c 14,15 python -I scripts/train_rnnt.py --mode B --micro 2 --out $DB --steps 60 --warmup 3 --decay-from 0 --eval-steps '' --ckpt-steps none --log-every 10 --gstat-every 0 --rnnt-detach-steps 0 --first-long --workers 2 --dump-limit 8 > logs/rdry5_B.log 2>&1 || { echo DRY5_KO; tail -n 25 logs/rdry5_B.log; exit 1; }
grep -h -e 'pas 1 ' -e 'pas 10 ' -e 'pas 30 ' -e 'pas 60 ' -e OOM -e FIN_TRAIN -e FIN_DUMP logs/rdry5_B.log | cut -c1-320
grep -q 'FIN_TRAIN pas 60 .* oom 0' logs/rdry5_B.log || { echo PIRE_CAS_OOM; exit 1; }
echo ESSAI_PIRE_CAS_OK
while pgrep -f infer_selx > /dev/null; do sleep 30; done
echo TRANSCRIPTION_TEST_TERMINEE $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_rnnt.py --mode A --micro 2 --gstat-every 0 --out runs/rnnt_A > logs/rnnt_A.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_rnnt.py --mode B --micro 2 --gstat-every 0 --out runs/rnnt_B > logs/rnnt_B.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || { tail -n 25 logs/rnnt_A.log logs/rnnt_B.log; exit 1; }
grep -h FIN_TRAIN logs/rnnt_A.log logs/rnnt_B.log
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models avg70=lm/val_logprobs_w2vavg70.pkl,ctcA=runs/rnnt_A/val_lp.pkl,ctcB=runs/rnnt_B/val_lp.pkl --ref avg70 --procs 14 --out diag_rnnt/eval_ctc.json > logs/rnnt_eval_ctc.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/rnnt_eval_ctc.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/rnnt_eval_ctc.log
taskset -c 0-13 python -I scripts/analyze_rnnt.py --runA runs/rnnt_A --runB runs/rnnt_B --out diag_rnnt/rnnt_analyse.json --procs 12 > logs/rnnt_analyse.log 2>&1 || { echo ANA_KO; tail -n 30 logs/rnnt_analyse.log; exit 1; }
grep -E '^(clips|GLOUTON|PRODUCTION|SYSTEME_A|CHOIX|COURBES|FIN_ANALYSE)' logs/rnnt_analyse.log | cut -c1-900
sha256sum -c diag_rnnt/inputs_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
