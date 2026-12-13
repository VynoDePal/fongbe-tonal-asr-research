#!/bin/bash
# FonW2V Stage 2 : pilote de 1 000 pas, strategie A. Supprime d'abord le checkpoint du Stage 0 (demande utilisateur).
cd /workspace/fonw2v/code_r3 || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=/workspace/omni-venv/bin/python
TR=/workspace/omni-venv/bin/torchrun
R=/workspace/fonw2v/runs
O=$R/stage2
[ -e $O ] && { echo DEJA_PRESENT; exit 1; }
$PY -I -m unittest discover -s tests -t . > /workspace/fonw2v/tests_r3.log 2>&1 || { echo TESTS_KO; tail -n 20 /workspace/fonw2v/tests_r3.log; exit 1; }
tail -n 1 /workspace/fonw2v/tests_r3.log
ps -eo args | grep -E 'torchrun|train_ssl|infer_selx|train_w2v|train_ctc' | grep -v grep && { echo GPU_OCCUPE; exit 1; }
D=$R/stage0/ckpt_step000015
if [ -d $D ]; then
  grep -q "$D" /workspace/zindi/diag_omni/preserve_sha256.txt && { echo PROTEGE $D; exit 1; }
  s=$(du -sh $D | cut -f1); rm -rf -- $D; echo SUPPRIME $s $D
else echo ABSENT $D; fi
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 16 ] || { echo DISQUE_INSUFFISANT; exit 1; }
echo DEBUT $(date -u +%H:%M:%S)
$TR --standalone --nproc_per_node 2 scripts/train_ssl.py --config configs/training/stage2.yaml --out $O > $R/stage2.log 2>&1 || { echo STAGE2_KO; grep -v -i warn $R/stage2.log | tail -n 30 | cut -c1-400; exit 1; }
$PY -I scripts/summarize_run.py $O > $R/stage2_summary.md
cat $R/stage2_summary.md
grep -E 'ALLOCATEUR|CHECKPOINT|ARRET' $R/stage2.log | cut -c1-300
du -sh $R/*; df -h /workspace | tail -n 1
echo FIN_TOUT $(date -u +%H:%M:%S)
