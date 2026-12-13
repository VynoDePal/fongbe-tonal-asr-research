#!/bin/bash
# Moyenne des poids w2vpl (A) et w2vjml_ext (B), poids de A 0.3 / 0.5 / 0.7 (sources en lecture seule),
# log-probabilites de validation, KenLM AJ_5 + bootstrap (reference jmlx puis pl), N-best + verification XLS-R (systeme A) + bootstrap.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_plavg; mkdir -p $O
for w in 30 50 70; do [ -e runs/plavg$w ] && { echo DEJA_PRESENT plavg$w; exit 1; }; done
pgrep -f python > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
sha256sum runs/w2vpl/best.pt runs/w2vjml_ext/best.pt > $O/inputs_sha256.txt
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); [ "$F" -ge 10 ] || { echo DISQUE_INSUFFISANT $F; exit 1; }
python -I scripts/avg_w2v.py runs/w2vpl/best.pt runs/w2vjml_ext/best.pt 0.3,0.5,0.7 runs/plavg > logs/plavg.log 2>&1 || { echo AVG_KO; tail -n 20 logs/plavg.log; exit 1; }
grep -E 'cles|ecrit|FIN' logs/plavg.log
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/plavg50/best.pt lm/val_logprobs_plavg50.pkl > logs/dump_val_plavg50.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 python -I scripts/dump_val_logprobs_w2v.py runs/plavg70/best.pt lm/val_logprobs_plavg70.pkl > logs/dump_val_plavg70.log 2>&1 &
P2=$!
wait $P1 || { echo DUMP_KO50; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/plavg30/best.pt lm/val_logprobs_plavg30.pkl > logs/dump_val_plavg30.log 2>&1 || { echo DUMP_KO30; exit 1; }
wait $P2 || { echo DUMP_KO70; exit 1; }
echo FIN_DUMP $(date -u +%H:%M:%S)
M=jmlx=lm/val_logprobs_w2vjmlx.pkl,pl=lm/val_logprobs_w2vpl.pkl,a30=lm/val_logprobs_plavg30.pkl,a50=lm/val_logprobs_plavg50.pkl,a70=lm/val_logprobs_plavg70.pkl
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models $M --ref jmlx --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_jmlx.json > logs/plavg_eval_jmlx.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/plavg_eval_jmlx.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/plavg_eval_jmlx.log | cut -c1-1500
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models pl=lm/val_logprobs_w2vpl.pkl,a30=lm/val_logprobs_plavg30.pkl,a50=lm/val_logprobs_plavg50.pkl,a70=lm/val_logprobs_plavg70.pkl --ref pl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_pl.json > logs/plavg_eval_pl.log 2>&1 || { echo EVAL2_KO; exit 1; }
grep -E '^RES|FIN_EVAL' logs/plavg_eval_pl.log | cut -c1-1500
for w in 30 50 70; do
  T=a$w
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_plavg$w.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$T.pkl > logs/plavg_nb_$T.log 2>&1 || { echo NB_KO $T; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$T.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$T.json --dump $O/sel_$T.pkl --procs 12 > logs/plavg_sel_$T.log 2>&1 || { echo SEL_KO $T; exit 1; }
  python -I scripts/cmp_align.py diag_jml/sel_jmlx_AJ.pkl $O/sel_$T.pkl $O/cmp_$T-vs-jmlx.json > logs/plavg_cmp_$T-jmlx.log 2>&1
  echo CMP $T vs jmlx; grep RESUME logs/plavg_cmp_$T-jmlx.log | cut -c1-3000
  python -I scripts/cmp_align.py diag_jmlpl/sel_pl_AJ.pkl $O/sel_$T.pkl $O/cmp_$T-vs-pl.json > logs/plavg_cmp_$T-pl.log 2>&1
  echo CMP $T vs pl; grep RESUME logs/plavg_cmp_$T-pl.log | cut -c1-3000
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
