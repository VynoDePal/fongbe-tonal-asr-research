#!/bin/bash
# Idee du 2e du WAXAL : penalite sur le blanc CTC. a3h + AJ_5, reglage sur nb_1000, test 2590 + bootstrap face a bp=0,
# puis si bp>0 : N-best + verification XLS-R + bootstrap apparie face au systeme a3h + AJ_5 (diag_avgsc/sel_avgsc3h.pkl). Aucun entrainement.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_blankpen; mkdir -p $O logs
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in eval_blank.py make_bp_pkl.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s lm/AJ_5.bin ] && [ -s lm/AJ.unigrams.txt ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 6 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum lm/AJ_5.bin lm/val_logprobs_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl lm/val_logprobs_xlsr_ext_int8.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
taskset -c 0-13 python -I scripts/eval_blank.py --pkl lm/val_logprobs_avgsc3h.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_blank.json > logs/blankpen_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/blankpen_eval.log; exit 1; }
grep -E '^RES|BP_CHOISI|FIN_EVAL' logs/blankpen_eval.log | cut -c1-1500
BP=$(grep BP_CHOISI logs/blankpen_eval.log | awk '{print $2}')
if [ "$BP" = "0.0" ]; then echo AUCUNE_PENALITE_RETENUE; else
  python -I scripts/make_bp_pkl.py lm/val_logprobs_avgsc3h.pkl $O/val_logprobs_avgsc3h_bp.pkl $BP || { echo PKL_KO; exit 1; }
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl $O/val_logprobs_avgsc3h_bp.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_bp.pkl > logs/blankpen_nb.log 2>&1 || { echo NB_KO; tail -n 20 logs/blankpen_nb.log; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_bp.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_bp.json --dump $O/sel_bp.pkl --procs 12 > logs/blankpen_sel.log 2>&1 || { echo SEL_KO; tail -n 20 logs/blankpen_sel.log; exit 1; }
  echo CHOIX; grep CHOIX logs/blankpen_sel.log | head -n 1 | cut -c1-1200
  python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_bp.pkl $O/cmp_bp-vs-a3h.json > logs/blankpen_cmp.log 2>&1
  echo CMP bp vs a3h; grep RESUME logs/blankpen_cmp.log | cut -c1-3000
fi
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
