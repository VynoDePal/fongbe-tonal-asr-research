#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
torchrun --standalone --nproc_per_node 2 scripts/train_whisper.py --out runs/whisper_smoke --steps 40 --eval-every 20 --eval-limit 80 --log-every 5 --warmup 20 --workers 6 --ckpt-layers > logs/whisper_smoke.log 2>&1; echo FIN_SMOKE $?
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
