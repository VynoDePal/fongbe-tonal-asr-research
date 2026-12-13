#!/bin/bash
# Evaluation de w2vsc (InterCTC + SC-CTC) : attend les log-probabilites de validation, KenLM AJ_5 + bootstrap contre a30, w2vpl, w2vjml_ext,
# puis N-best + verification XLS-R (systeme A) + bootstrap apparie contre a30 et w2vjml_ext. Lecture seule des checkpoints.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_w2vsc; mkdir -p $O
until grep -q FIN_TOUT logs/run_w2vsc.log; do
  grep -qE 'DUMP_KO|TRAIN_KO' logs/run_w2vsc.log && { echo DUMP_KO; exit 1; }
  sleep 20
done
[ -s lm/val_logprobs_w2vsc.pkl ] || { echo LP_ABSENT; exit 1; }
sha256sum runs/w2vsc/best.pt > $O/w2vsc_best_sha256.txt
echo DEBUT_EVAL $(date -u +%H:%M:%S)
M=a30=lm/val_logprobs_plavg30.pkl,jmlx=lm/val_logprobs_w2vjmlx.pkl,pl=lm/val_logprobs_w2vpl.pkl,sc=lm/val_logprobs_w2vsc.pkl
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models $M --ref a30 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_a30.json > logs/w2vsc_eval_a30.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/w2vsc_eval_a30.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/w2vsc_eval_a30.log | cut -c1-1500
taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_w2vsc.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_sc_AJ.pkl > logs/w2vsc_nb_val.log 2>&1 || { echo NB_KO; exit 1; }
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_sc_AJ.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_sc_AJ.json --dump $O/sel_sc_AJ.pkl --procs 12 > logs/w2vsc_sel_val.log 2>&1 || { echo SEL_KO; exit 1; }
python -I scripts/cmp_align.py diag_plavg/sel_a30.pkl $O/sel_sc_AJ.pkl $O/cmp_sc_vs_a30.json > logs/w2vsc_cmp_a30.log 2>&1
echo CMP sc vs a30; grep RESUME logs/w2vsc_cmp_a30.log | cut -c1-3000
python -I scripts/cmp_align.py diag_jml/sel_jmlx_AJ.pkl $O/sel_sc_AJ.pkl $O/cmp_sc_vs_jmlx.json > logs/w2vsc_cmp_jmlx.log 2>&1
echo CMP sc vs jmlx; grep RESUME logs/w2vsc_cmp_jmlx.log | cut -c1-3000
sha256sum -c $O/w2vsc_best_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
