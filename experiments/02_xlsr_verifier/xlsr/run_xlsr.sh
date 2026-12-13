#!/bin/bash
# Affinage complet XLS-R 300M : 25 000 pas, plateau (patience 2) puis decroissance sur 4 000 pas et arret anticipe, min 8 000 pas.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
test -e runs/xlsr && { echo RUN_EXISTE; exit 1; }
torchrun --standalone --nproc_per_node 2 scripts/train_xlsr.py --out runs/xlsr --steps 25000 --enc-lr 1e-4 --head-lr 5e-4 --freeze-steps 500 --warmup 1000 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 4000 --min-steps 8000 --mask-prob 0.25 --mask-feat 0.05 --layerdrop 0.0 > logs/xlsr.log 2>&1 || { echo TRAIN_KO; exit 1; }
echo FIN_TRAIN
