#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
CUDA_VISIBLE_DEVICES=0 python -I scripts/eval_whisper.py --ckpt runs/whisper/best.pt --set general --limit 16 --out runs/whisper/smoke_general.jsonl > logs/whisper_eval_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 30 logs/whisper_eval_smoke.log; exit 1; }
grep RESULTAT logs/whisper_eval_smoke.log; echo SMOKE_OK
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/eval_whisper.py --ckpt runs/whisper/best.pt --set general --out runs/whisper/val_general.jsonl > logs/whisper_eval_general.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/eval_whisper.py --ckpt runs/whisper/best.pt --set religious --out runs/whisper/val_religious.jsonl > logs/whisper_eval_religious.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_EVAL $R1 $R2
grep -h RESULTAT logs/whisper_eval_general.log logs/whisper_eval_religious.log
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
