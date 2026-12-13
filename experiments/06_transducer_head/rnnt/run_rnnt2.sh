#!/bin/bash
# Reprise de run_rnnt.sh apres durcissement memoire (tests et essai 20 pas deja OK) : essai pire cas B, attente de la transcription du test,
# 2000 pas A et B, evaluation KenLM A_5 + bootstrap, analyse du transducteur.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for d in runs/rnnt_A runs/rnnt_B; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
TAG=$(date +%H%M%S); DB=runs/rdry2_B_$TAG
CUDA_VISIBLE_DEVICES=1 taskset -c 14,15 python -I scripts/train_rnnt.py --mode B --out $DB --steps 12 --warmup 3 --decay-from 0 --eval-steps '' --ckpt-steps none --log-every 1 --gstat-every 1 --rnnt-detach-steps 0 --first-long --workers 2 --dump-limit 8 > logs/rdry2_B.log 2>&1 || { echo DRY2_KO; tail -n 25 logs/rdry2_B.log; exit 1; }
grep -h -e 'gradients pas 1 ' -e 'pas 1 ' -e 'pas 12 ' -e OOM -e statistique -e FIN_TRAIN logs/rdry2_B.log | cut -c1-320
echo ESSAI_PIRE_CAS_OK
while pgrep -f infer_selx > /dev/null; do sleep 30; done
echo TRANSCRIPTION_TEST_TERMINEE $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/train_rnnt.py --mode A --out runs/rnnt_A --gstat-every 250 > logs/rnnt_A.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/train_rnnt.py --mode B --out runs/rnnt_B --gstat-every 250 > logs/rnnt_B.log 2>&1 &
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
