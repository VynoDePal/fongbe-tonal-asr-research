#!/bin/bash
cd /workspace/zindi
mkdir -p kd
for g in 0 1; do CUDA_VISIBLE_DEVICES=$g python -I scripts/dump_teacher_train.py $g 2 kd/teacher_$g > logs/dump_teacher_$g.log 2>&1 & done
wait
grep -h FIN logs/dump_teacher_*.log
ls -la kd
test -s kd/teacher_0.json && test -s kd/teacher_1.json || { echo DUMP_KO; exit 1; }
echo FIN_DUMP
rm -rf runs/kd_smoke
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node 2 scripts/train_ctc_kd.py --out runs/kd_smoke --steps 20 --eval-every 20 --eval-limit 40 --warmup 5 --workers 2 --log-every 5 --init runs/b1u/best.pt --extra-ids scripts/uncertain_keep.txt --teacher kd/teacher_0,kd/teacher_1 --kd-weight 1.0 --freeze-steps 0 --enc-lr 3e-5 --head-lr 1e-4 --max-sec 90 --max-utt 30 --seed 20261127 > logs/kd_smoke.log 2>&1
grep -q "FIN meilleur" logs/kd_smoke.log || { echo SMOKE_KO; exit 1; }
echo FIN_SMOKE
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node 2 scripts/train_ctc_kd.py --out runs/kd --steps 6000 --eval-every 1000 --warmup 300 --workers 4 --log-every 100 --init runs/b1u/best.pt --extra-ids scripts/uncertain_keep.txt --teacher kd/teacher_0,kd/teacher_1 --kd-weight 1.0 --freeze-steps 0 --enc-lr 3e-5 --head-lr 1e-4 --max-sec 90 --max-utt 30 --seed 20261127 > logs/kd.log 2>&1
echo FIN_TOUT
