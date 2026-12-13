#!/bin/bash
# w2v-BERT 2.0 depuis le modele de base + InterCTC + Self-Conditioned CTC (caracteres 8/16, tete partagee) + brouillons syllabes sans tons
# (4/12/20, tete dediee) : meme recette que les essais Omni A/B. Donnees, graine et calendrier de w2vsc (358,9 h, 50 000 pas au plus,
# plateau patience 3, decroissance 5000, au moins 15 000 pas). Relancable : reprise depuis runs/w2vsy/state.pt.
# Puis log-probabilites de validation, glouton + bootstrap et KenLM AJ_5 + bootstrap contre w2vsc et a3h. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_w2vsy; OUT=runs/w2vsy; mkdir -p $O logs
for f in train_w2vbert_sch.py scctc_h.py dump_val_logprobs_sch.py greedy_boot.py eval_lm_boot.py compare_w2vsy.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s diag_sylh/syl_vocab.json ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] && [ -s lm/val_logprobs_w2vsc.pkl ] && [ -s lm/val_logprobs_avgsc3h.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 10 ] || [ -e $OUT/state.pt ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --ckpt-layers --freeze-steps 500 --warmup 500 --enc-lr 5e-5 --head-lr 5e-4 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --sc-taps 8,16 --sc-weight 0.3 --sc-cond 1 --syl-taps 4,12,20 --syl-weight 0.15 --syl-lr 5e-4 --syl-vocab diag_sylh/syl_vocab.json --seed 20261204"
if [ ! -e $OUT/state.pt ]; then
  torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sch.py --out runs/w2vsy_dry --steps 10 --warmup 5 --freeze-steps 0 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $(echo $COMMON | sed 's/--freeze-steps 500 --warmup 500 //') > logs/w2vsy_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/w2vsy_dry.log | tail -n 30; exit 1; }
  grep -E 'etiquettes corrigees|clips externes|syllabes vocab|train |syl_taps|sc_taps|parametres|groupe syllabes|pas (1|5|10) |EVAL|FIN' logs/w2vsy_dry.log | cut -c1-320
  grep -q 'syl_taps \[4, 12, 20\]' logs/w2vsy_dry.log || { echo SYL_TAPS_NON_VERIFIES; exit 1; }
  rm -rf runs/w2vsy_dry; echo DRY_OK $(date -u +%H:%M:%S)
fi
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sch.py --out $OUT --steps 50000 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 3 --decay-steps 5000 --min-steps 15000 --resume $COMMON >> logs/w2vsy.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/w2vsy.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|reprise' logs/w2vsy.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
python3 -I scripts/compare_w2vsy.py > logs/w2vsy_compare.log 2>&1; cat logs/w2vsy_compare.log
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sch.py $OUT/best.pt lm/val_logprobs_w2vsy.pkl > logs/dump_val_w2vsy.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2vsy.log; exit 1; }
python3 -I scripts/greedy_boot.py sc sc=lm/val_logprobs_w2vsc.pkl a3h=lm/val_logprobs_avgsc3h.pkl sy=lm/val_logprobs_w2vsy.pkl $O/greedy_vs_w2vsc.json > logs/w2vsy_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/w2vsy_greedy.log; exit 1; }
grep GLOUTON logs/w2vsy_greedy.log | cut -c1-900
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models sc=lm/val_logprobs_w2vsc.pkl,a3h=lm/val_logprobs_avgsc3h.pkl,sy=lm/val_logprobs_w2vsy.pkl --ref sc --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_w2vsc.json > logs/w2vsy_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/w2vsy_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/w2vsy_eval.log | cut -c1-1500
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
