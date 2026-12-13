#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
rm -f runs/whisper_smoke/best.pt runs/whisper_smoke/last.pt
torchrun --standalone --nproc_per_node 2 scripts/train_whisper.py --out runs/whisper --steps 25000 --enc-lr 5e-6 --dec-lr 1e-5 --warmup 500 --max-sec 90 --eval-every 1000 --log-every 100 --workers 6 --ckpt-layers --plateau --patience 2 --decay-steps 4000 --min-steps 8000 > logs/whisper.log 2>&1; echo FIN_TRAIN $?
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
