#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/eval_whisper.py --ckpt runs/whisper/best.pt --set general --max-clips 8 --eval-sec 60 --out runs/whisper/val_general.jsonl > logs/whisper_eval_general.log 2>&1; echo FIN_GENERAL $?
grep -h RESULTAT logs/whisper_eval_general.log
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
