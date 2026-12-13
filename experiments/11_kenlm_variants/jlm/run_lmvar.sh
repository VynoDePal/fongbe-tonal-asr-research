#!/bin/bash
# Test de trois KenLM avec a3h : AJ_5 (temoin), LAJU_5, LAJUP_5 (build_lm_var.py). KenLM seul + bootstrap face a AJ_5 (eval_lm_var.py),
# puis N-best + verification XLS-R + bootstrap apparie face au systeme a3h + AJ_5 (diag_avgsc/sel_avgsc3h.pkl). Aucun entrainement.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_lmvar; mkdir -p $O logs
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in build_lm_var.py eval_lm_var.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s lm/AJ_5.bin ] && [ -s lm/AJ.txt ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl3h/sel_A/labels_m2.csv ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 4 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum lm/AJ_5.bin lm/AJ.txt lm/val_logprobs_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
python3 -I scripts/build_lm_var.py > logs/lmvar_build.log 2>&1 || { echo BUILD_KO; tail -n 20 logs/lmvar_build.log; exit 1; }
cat logs/lmvar_build.log
L=AJ=lm/AJ_5.bin:lm/AJ.unigrams.txt,LAJU=lm/LAJU_5.bin:lm/LAJU.unigrams.txt,LAJUP=lm/LAJUP_5.bin:lm/LAJUP.unigrams.txt
taskset -c 0-13 python -I scripts/eval_lm_var.py --pkl lm/val_logprobs_avgsc3h.pkl --lms $L --ref AJ --procs 14 --out $O/eval_lm.json > logs/lmvar_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/lmvar_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/lmvar_eval.log | cut -c1-1500
for v in LAJU LAJUP; do
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_avgsc3h.pkl --lm lm/$v'_5.bin' --uni lm/$v.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$v.pkl > logs/lmvar_nb_$v.log 2>&1 || { echo NB_KO $v; tail -n 20 logs/lmvar_nb_$v.log; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$v.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$v.json --dump $O/sel_$v.pkl --procs 12 > logs/lmvar_sel_$v.log 2>&1 || { echo SEL_KO $v; tail -n 20 logs/lmvar_sel_$v.log; exit 1; }
  echo CHOIX $v; grep CHOIX logs/lmvar_sel_$v.log | head -n 1 | cut -c1-1200
  python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$v.pkl $O/cmp_$v-vs-AJ.json > logs/lmvar_cmp_$v.log 2>&1
  echo CMP $v vs AJ; grep RESUME logs/lmvar_cmp_$v.log | cut -c1-3000
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
