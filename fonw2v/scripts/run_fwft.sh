#!/bin/bash
# FonW2V pas 5 000 -> fine-tuning CTC en deux temps, puis evaluation face a a3h. Aucune suppression hors essais a blanc.
# Phase 1 : recette omA (OmniSC SC-CTC + syllabes, memes donnees que w2vsc : fiable, religieux hors JDG, incertaines corrigees,
#   JML transcrit + pseudo-etiquettes), audio brut comme le preentrainement, 20 000 pas max, plateau + arret anticipe.
# Phase 2 : passe a taux faible depuis le meilleur de la phase 1 sur donnees propres seules (recette w2vclean).
# Evaluation : glouton + KenLM AJ_5 + bootstrap, N-best + verification XLS-R + bootstrap apparie face a a3h.
set -u
C=/workspace/fonw2v/code_r6
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
O=diag_fwft; A1=runs/fwft1; A2=runs/fwft2
FT=/workspace/fonw2v/runs/stage3/ckpt_step005000/state.pt
TR=$C/downstream/asr/fw_train_ft.py; DV=$C/downstream/asr/fw_dump_val.py; CMP=$C/downstream/asr/fw_compare.py
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in omni_sc.py eval_lm_boot.py greedy_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
for f in $TR $DV $CMP; do [ -f $f ] || { echo ABSENT $f; exit 1; }; done
[ -s diag_sylh/syl_vocab.json ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s lm/AJ_5.bin ] && [ -s lm/AJ.unigrams.txt ] || { echo ENTREES_ABSENTES; exit 1; }
ps -eo args | grep -E "torchrun|train_|infer_selx|dump_val|wnb_prepare|eval_lm" | grep -v grep | grep -v run_fwft && { echo PROCESSUS_ACTIF; exit 1; }
mkdir -p $O logs
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 14 ] || [ -e $A1 ] || { echo DISQUE_INSUFFISANT; exit 1; }
(cd $(dirname $FT) && sha256sum -c state.pt.sha256) || { echo SHA_FT_KO; exit 1; }
grep -E "syl_vocab|train_lam12|extra_jml_pl" diag_omsc/inputs_sha256.txt | sha256sum -c || { echo DONNEES_DIFFERENTES_DE_OMA; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum $FT diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv lm/val_logprobs_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl lm/val_logprobs_xlsr_ext_int8.pkl lm/AJ_5.bin > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
HEADS="--syl-vocab diag_sylh/syl_vocab.json --sc-taps 8,16 --sc-weight 0.3 --sc-cond 1 --syl-taps 4,12,20 --syl-weight 0.15 --no-norm --eff-batches 2 --max-sec 90"
EXTRA="--extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv"
P1="--steps 20000 --warmup 500 --freeze-steps 500 --enc-lr 5e-5 --head-lr 5e-4 --syl-lr 5e-4 --plateau --patience 2 --decay-steps 4000 --min-steps 6000 --eval-every 1000 --log-every 100 --workers 6 --seed 20261206"
P2="--steps 4000 --warmup 200 --freeze-steps 0 --enc-lr 5e-6 --head-lr 1.5e-5 --syl-lr 1.5e-5 --plateau --patience 1 --decay-steps 2000 --min-steps 1000 --eval-every 1000 --log-every 100 --workers 6 --seed 20261208"
TRS="torchrun --standalone --nproc_per_node 2"
if [ ! -e $O/smoke_ok ]; then
  rm -rf runs/fwft_dry runs/fwft_dry2; rm -f lm/fwft_dry.pkl
  DRY="--warmup 5 --freeze-steps 0 --eval-every 5 --eval-limit 16 --log-every 5 --workers 4 --plateau --patience 1 --decay-steps 100"
  { $TRS $TR --out runs/fwft_dry --init-from $FT $HEADS $EXTRA $DRY --steps 10 &&
    $TRS $TR --out runs/fwft_dry --init-from $FT $HEADS $EXTRA $DRY --steps 15 --resume &&
    CUDA_VISIBLE_DEVICES=0 python -I $DV runs/fwft_dry/best.pt lm/fwft_dry.pkl 8 &&
    $TRS $TR --out runs/fwft_dry2 --init-omsc runs/fwft_dry/best.pt $HEADS $DRY --steps 5 --syl-lr 1.5e-5 --head-lr 1.5e-5 --enc-lr 5e-6 --no-state; } > logs/fwft_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/fwft_dry.log | tail -n 30 | cut -c1-400; exit 1; }
  grep -E "init depuis|init omsc|cles|etiquettes|clips externes|train |parametres|reprise|pas (1|5|10|15) |EVAL|FIN|audio_brut" logs/fwft_dry.log | cut -c1-300
  grep -q "cles 430" logs/fwft_dry.log || { echo INIT_FONW2V_NON_VERIFIEE; exit 1; }
  grep -q "reprise pas 10" logs/fwft_dry.log || { echo REPRISE_NON_VERIFIEE; exit 1; }
  grep -q "audio_brut True" logs/fwft_dry.log || { echo AUDIO_BRUT_NON_VERIFIE; exit 1; }
  grep -q "init omsc depuis runs/fwft_dry/best.pt" logs/fwft_dry.log || { echo INIT_PHASE2_NON_VERIFIEE; exit 1; }
  [ $(grep -c "clips externes" logs/fwft_dry.log) -eq 2 ] || { echo DONNEES_PHASE2_SUSPECTES; exit 1; }
  rm -rf runs/fwft_dry runs/fwft_dry2; rm -f lm/fwft_dry.pkl; touch $O/smoke_ok; echo DRY_OK $(date -u +%H:%M:%S)
fi
if [ ! -e $A1/last.pt ]; then
  $TRS $TR --out $A1 --init-from $FT $HEADS $EXTRA $P1 --resume >> logs/fwft1.log 2>&1 || { echo TRAIN1_KO; grep -v -i warn logs/fwft1.log | tail -n 30 | cut -c1-400; exit 1; }
fi
grep -E "train |EVAL|stagnation|arret|FIN|init depuis|reprise" logs/fwft1.log | cut -c1-300
python3 -I $CMP > logs/fwft_compare.log 2>&1; cat logs/fwft_compare.log
echo FIN_PHASE1 $(date -u +%H:%M:%S)
if [ ! -e $A2/last.pt ]; then
  F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
  [ "$F" -ge 7 ] || [ -e $A2 ] || { echo DISQUE_INSUFFISANT_P2; exit 1; }
  $TRS $TR --out $A2 --init-omsc $A1/best.pt $HEADS $P2 --resume >> logs/fwft2.log 2>&1 || { echo TRAIN2_KO; grep -v -i warn logs/fwft2.log | tail -n 30 | cut -c1-400; exit 1; }
fi
grep -E "train |EVAL|stagnation|arret|FIN|init omsc|clips externes|etiquettes" logs/fwft2.log | cut -c1-300
grep -qE "clips externes|etiquettes corrigees" logs/fwft2.log && { echo DONNEES_EXTRA_PHASE2; exit 1; }
python3 -I $CMP > logs/fwft_compare.log 2>&1; cat logs/fwft_compare.log
echo FIN_PHASE2 $(date -u +%H:%M:%S)
for N in fwft1 fwft2; do
  [ -s lm/val_logprobs_$N.pkl ] || CUDA_VISIBLE_DEVICES=0 python -I $DV runs/$N/best.pt lm/val_logprobs_$N.pkl > logs/dump_val_$N.log 2>&1 || { echo DUMP_KO $N; tail -n 20 logs/dump_val_$N.log; exit 1; }
  head -n 1 logs/dump_val_$N.log | cut -c1-300
  python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl $N=lm/val_logprobs_$N.pkl $O/greedy_$N.json > logs/fwft_greedy_$N.log 2>&1 || { echo GREEDY_KO $N; tail -n 20 logs/fwft_greedy_$N.log; exit 1; }
  grep GLOUTON logs/fwft_greedy_$N.log | cut -c1-900
  [ -s $O/eval_AJ5_$N.json ] || taskset -c 0-13 python -I scripts/eval_lm_boot.py --models a3h=lm/val_logprobs_avgsc3h.pkl,$N=lm/val_logprobs_$N.pkl --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_$N.json > logs/fwft_eval_$N.log 2>&1 || { echo EVAL_KO $N; tail -n 20 logs/fwft_eval_$N.log; exit 1; }
  grep -E "^RES|FIN_EVAL" logs/fwft_eval_$N.log | cut -c1-1500
done
N=fwft2
[ -s $O/nb_$N.pkl ] || taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_$N.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$N.pkl > logs/fwft_nb_$N.log 2>&1 || { echo NB_KO; tail -n 20 logs/fwft_nb_$N.log; exit 1; }
[ -s $O/sel_$N.pkl ] || taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$N.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$N.json --dump $O/sel_$N.pkl --procs 12 > logs/fwft_sel_$N.log 2>&1 || { echo SEL_KO; tail -n 20 logs/fwft_sel_$N.log; exit 1; }
echo CHOIX $N; grep CHOIX logs/fwft_sel_$N.log | head -n 1 | cut -c1-1200
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$N.pkl $O/cmp_$N-vs-a3h.json > logs/fwft_cmp_$N.log 2>&1
echo CMP $N vs a3h; grep RESUME logs/fwft_cmp_$N.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ": OK"; echo SHA_APRES_VERIFIE
du -sh $A1 $A2; df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
