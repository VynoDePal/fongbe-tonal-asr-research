#!/bin/bash
# FonW2V : corpus_v2 (livre 2SA reserve a la validation religieuse), Stage 0 (15 pas, controles), Stage 1 (100 pas),
# controle de reprise (pas 50 -> 100 sans sauvegarde ni validation) et resume. Aucun entrainement au-dela de 100 pas.
cd /workspace/fonw2v/code_r2 || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=/workspace/omni-venv/bin/python
TR=/workspace/omni-venv/bin/torchrun
W=/workspace/fonw2v
R=$W/runs
echo DEBUT $(date -u +%H:%M:%S)
$PY -I -m unittest discover -s tests -t . > $W/tests_r2.log 2>&1 || { echo TESTS_KO; tail -n 20 $W/tests_r2.log; exit 1; }
tail -n 3 $W/tests_r2.log
if [ ! -e $W/corpus_v2/done ]; then
  $PY -I scripts/prepare_dataset.py --config configs/data/corpus_v2.yaml > $W/prepare_v2.log 2>&1 || { echo PREP_KO; tail -n 20 $W/prepare_v2.log; exit 1; }
fi
grep -E 'TOTAUX|SPLITS' $W/prepare_v2.log
$PY -I scripts/validate_dataset.py --corpus $W/corpus_v2 --sample-read 2000 > $W/validate_v2.log 2>&1 || { echo VALIDATION_KO; cat $W/validate_v2.log; exit 1; }
tail -n 2 $W/validate_v2.log
grep -A7 '## Repartition' $W/corpus_v2/report.md
ps -eo args | grep -E 'torchrun|infer_selx|train_w2v|train_ctc' | grep -v grep && { echo GPU_OCCUPE; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 16 ] || { echo DISQUE_INSUFFISANT; exit 1; }
mkdir -p $R
if [ ! -e $R/stage0/done ]; then
  $TR --standalone --nproc_per_node 2 scripts/train_ssl.py --config configs/training/stage0.yaml --out $R/stage0 --check > $R/stage0.log 2>&1 || { echo STAGE0_KO; grep -v -i warn $R/stage0.log | tail -n 40; exit 1; }
fi
grep -E 'MODELE|DONNEES|VALIDATION_FIXE|CHECK|ANOMALIE|CHECKPOINT|FIN' $R/stage0.log | cut -c1-700
grep -E '^[0-9:]+ PAS ' $R/stage0.log | cut -c1-400
grep -q CHECK_OK $R/stage0.log || { echo STAGE0_CHECK_KO; exit 1; }
echo STAGE0_OK $(date -u +%H:%M:%S)
if [ ! -e $R/stage1/done ]; then
  $TR --standalone --nproc_per_node 2 scripts/train_ssl.py --config configs/training/stage1.yaml --out $R/stage1 > $R/stage1.log 2>&1 || { echo STAGE1_KO; grep -v -i warn $R/stage1.log | tail -n 40; exit 1; }
fi
echo STAGE1_OK $(date -u +%H:%M:%S)
C=$R/stage1/ckpt_step000050/state.pt
(cd $R/stage1/ckpt_step000050 && sha256sum -c state.pt.sha256) || { echo SHA_CKPT50_KO; exit 1; }
if [ ! -e $R/stage1_resume/done ]; then
  $TR --standalone --nproc_per_node 2 scripts/train_ssl.py --config configs/training/stage1.yaml --out $R/stage1_resume --resume $C --no-save --no-validate > $R/stage1_resume.log 2>&1 || { echo REPRISE_KO; grep -v -i warn $R/stage1_resume.log | tail -n 30; exit 1; }
fi
grep -E 'REPRISE|FIN' $R/stage1_resume.log | cut -c1-300
$PY -I scripts/compare_runs.py $R/stage1/metrics.jsonl $R/stage1_resume/metrics.jsonl
$PY -I scripts/summarize_run.py $R/stage0 > $R/stage0_summary.md
$PY -I scripts/summarize_run.py $R/stage1 > $R/stage1_summary.md
cat $R/stage1_summary.md
grep -E 'ANOMALIE|CHECKPOINT' $R/stage1.log | cut -c1-300
du -sh $R/*; df -h /workspace | tail -n 1
echo FIN_TOUT $(date -u +%H:%M:%S)
