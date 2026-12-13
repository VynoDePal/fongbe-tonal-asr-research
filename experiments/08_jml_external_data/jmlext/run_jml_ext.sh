#!/bin/bash
# Poursuite de w2vjml (runs/w2vjml/best.pt, pas 6000, lu sans modification) : taux plus bas, nouvel ordre des donnees,
# 6000 pas au plus avec decroissance sur plateau (patience 2) ; puis log-probabilites, KenLM + bootstrap, systeme A + bootstrap.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
[ -e runs/w2vjml_ext ] && { echo DEJA_PRESENT; exit 1; }
until grep -q FIN_DUMP logs/run_jml.log; do
  pgrep -f run_jml.sh > /dev/null || { echo RUN_JML_ARRETE_SANS_DUMP; exit 1; }
  sleep 20
done
while pgrep -f dump_val_logprobs_w2v.py > /dev/null; do sleep 10; done
echo GPU_LIBRE $(date -u +%H:%M:%S)
sha256sum runs/w2vjml/best.pt > diag_jml/w2vjml_best_sha256.txt
COMMON='--freeze-steps 0 --max-sec 90 --ckpt-layers --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jml/jml_extra.csv --init runs/w2vjml/best.pt --seed 20261202'
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_jml.py --out runs/w2vjml_ext --steps 6000 --enc-lr 1e-5 --head-lr 3e-5 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 3000 --min-steps 2000 $COMMON > logs/w2vjml_ext.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/w2vjml_ext.log; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN' logs/w2vjml_ext.log | cut -c1-400
while pgrep -f run_jml.sh > /dev/null; do sleep 20; done
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/w2vjml_ext/best.pt lm/val_logprobs_w2vjmlx.pkl > logs/dump_val_w2vjmlx.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2vjmlx.log; exit 1; }
echo FIN_DUMP_EXT
for L in A AJ; do
  taskset -c 0-13 python -I scripts/eval_lm_boot.py --models avg70=lm/val_logprobs_w2vavg70.pkl,jml=lm/val_logprobs_w2vjml.pkl,jmlx=lm/val_logprobs_w2vjmlx.pkl --ref avg70 --lm lm/${L}_5.bin --uni lm/${L}.unigrams.txt --procs 14 --out diag_jml/evalx_${L}5.json > logs/jmlx_eval_${L}5.log 2>&1 || { echo EVAL_KO $L; tail -n 20 logs/jmlx_eval_${L}5.log; exit 1; }
  grep -E '^RES|FIN_EVAL' logs/jmlx_eval_${L}5.log
  T=jmlx_$L
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_w2vjmlx.pkl --lm lm/${L}_5.bin --uni lm/${L}.unigrams.txt --all --beams 32 --K 16 --procs 14 --out diag_jml/nb_$T.pkl > logs/jml_nb_$T.log 2>&1 || { echo NB_KO $T; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_jml/nb_$T.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out diag_jml/sel_$T.json --dump diag_jml/sel_$T.pkl --procs 12 > logs/jml_sel_$T.log 2>&1 || { echo SEL_KO $T; exit 1; }
  python -I scripts/cmp_align.py diag_unc/selv_xlsr8.pkl diag_jml/sel_$T.pkl diag_jml/cmp_$T.json > logs/jml_cmp_$T.log 2>&1
  grep RESUME logs/jml_cmp_$T.log | cut -c1-3000
  [ -f diag_jml/sel_jml_$L.pkl ] && python -I scripts/cmp_align.py diag_jml/sel_jml_$L.pkl diag_jml/sel_$T.pkl diag_jml/cmp_jmlx_vs_jml_$L.json > logs/jml_cmp_x_vs_jml_$L.log 2>&1 && grep RESUME logs/jml_cmp_x_vs_jml_$L.log | cut -c1-3000
done
sha256sum -c diag_jml/w2vjml_best_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
