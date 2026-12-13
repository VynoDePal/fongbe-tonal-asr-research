#!/bin/bash
# Prolongation de XLS-R 300M depuis runs/xlsr/best.pt (pas 25 000) : 8 000 pas max, taux 3e-5 / 1e-4, warmup 300,
# plateau (patience 2, a partir de 2 000 pas) puis decroissance sur 3 000 pas : arret entre 5 000 et 8 000 pas.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
test -e runs/xlsr_ext && { echo RUN_EXISTE; exit 1; }
sha256sum runs/xlsr/best.pt > logs/xlsr_best_sha256.txt; chmod a-w runs/xlsr/best.pt
python -I scripts/patch_xlsr_ext.py || { echo PATCH_KO; exit 1; }
python -I -m py_compile scripts/train_xlsr_ext.py || { echo COMPILE_KO; exit 1; }
torchrun --standalone --nproc_per_node 2 scripts/train_xlsr_ext.py --init runs/xlsr/best.pt --step-offset 25000 --out runs/xlsr_ext --steps 8000 --enc-lr 3e-5 --head-lr 1e-4 --freeze-steps 0 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 3000 --min-steps 2000 --mask-prob 0.25 --mask-feat 0.05 --layerdrop 0.0 > logs/xlsr_ext.log 2>&1 || { echo TRAIN_KO; exit 1; }
echo FIN_TRAIN
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_xlsr.py runs/xlsr_ext/best.pt lm/val_logprobs_xlsr_ext.pkl > logs/dump_val_xlsr_ext.log 2>&1 || { echo DUMP_KO; exit 1; }
echo FIN_DUMP
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models w2v=lm/val_logprobs_w2v.pkl,xlsr=lm/val_logprobs_xlsr.pkl,xlsr_ext=lm/val_logprobs_xlsr_ext.pkl --ref w2v --procs 14 --out diag_unc/eval_xlsr_ext.json > logs/eval_xlsr_ext.log 2>&1 || { echo EVAL_KO; exit 1; }
sha256sum -c logs/xlsr_best_sha256.txt
echo FIN_TOUT
