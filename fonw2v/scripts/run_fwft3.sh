#!/bin/bash
# Option B : nouvel entrainement complet depuis FonW2V SSL (pas 5 000), recette de fwft1 (OmniSC SC-CTC + syllabes, memes 359 h que
# w2vsc), dropout et masque par defaut, 70 000 pas max : plateau (patience 3) puis decroissance lineaire sur 10 000 pas, declenchee
# au plus tard au pas 60 000, arret a la fin de la decroissance. Graine differente de fwft1. Puis finition courte sur donnees fiables
# (fwft4, sans etat de reprise) et evaluation KenLM AJ_5 + XLS-R + bootstrap face a a3h et a fwft2.
set -u
C=/workspace/fonw2v/code_r11
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
O=diag_fwft3; A1=runs/fwft3; A2=runs/fwft4
FT=/workspace/fonw2v/runs/stage3/ckpt_step005000/state.pt
TR=$C/downstream/asr/fw_train_ft.py; DV=$C/downstream/asr/fw_dump_val.py; CMP=$C/downstream/asr/fw_compare2.py
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in omni_sc.py ctc_model.py eval_lm_boot.py greedy_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
for f in $TR $DV $CMP; do [ -f $f ] || { echo ABSENT $f; exit 1; }; done
[ -s diag_sylh/syl_vocab.json ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s diag_fwft/sel_fwft2.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s lm/AJ_5.bin ] && [ -s lm/AJ.unigrams.txt ] || { echo ENTREES_ABSENTES; exit 1; }
ps -eo args | grep -E 'torchrun|fw_train_ft|infer_selx|dump_val|wnb_prepare|eval_lm|measure_frugality' | grep -v grep && { echo PROCESSUS_ACTIF; exit 1; }
mkdir -p $O logs
echo DEFAUTS_REGULARISATION; grep -n 'def __init__' scripts/ctc_model.py | head -n 3 | cut -c1-240
if [ -e runs/fwft2/state.pt ] || [ -e runs/fwft1/last.pt ]; then
  [ -s runs/fwft1/best.pt ] && [ -s runs/fwft2/best.pt ] && [ -s system_fwver_sel/model_int8.pt ] || { echo BEST_ABSENTS; exit 1; }
  rm -f runs/fwft2/state.pt runs/fwft1/last.pt && echo NETTOYAGE_OK runs/fwft2/state.pt runs/fwft1/last.pt
fi
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 12 ] || [ -e $A1 ] || { echo DISQUE_INSUFFISANT; exit 1; }
(cd $(dirname $FT) && sha256sum -c state.pt.sha256) || { echo SHA_FT_KO; exit 1; }
grep -E 'syl_vocab|train_lam12|extra_jml_pl' diag_omsc/inputs_sha256.txt | sha256sum -c || { echo DONNEES_DIFFERENTES; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum $FT diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv lm/val_logprobs_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl lm/val_logprobs_xlsr_ext_int8.pkl lm/AJ_5.bin > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
HEADS='--syl-vocab diag_sylh/syl_vocab.json --sc-taps 8,16 --sc-weight 0.3 --sc-cond 1 --syl-taps 4,12,20 --syl-weight 0.15 --no-norm --eff-batches 2 --max-sec 90'
EXTRA='--extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv'
P1='--steps 70000 --warmup 500 --freeze-steps 500 --enc-lr 5e-5 --head-lr 5e-4 --syl-lr 5e-4 --plateau --patience 3 --decay-steps 10000 --decay-latest 60000 --min-steps 6000 --eval-every 1000 --log-every 100 --workers 6 --seed 20261210'
P2='--steps 4000 --warmup 200 --freeze-steps 0 --enc-lr 5e-6 --head-lr 1.5e-5 --syl-lr 1.5e-5 --plateau --patience 1 --decay-steps 2000 --min-steps 1000 --eval-every 1000 --log-every 100 --workers 6 --seed 20261208 --no-state'
TRS='torchrun --standalone --nproc_per_node 2'
if [ ! -e $O/smoke_ok ]; then
  rm -rf runs/fwft3_dry runs/fwft3_dry2; rm -f lm/fwft3_dry.pkl
  DRY='--warmup 5 --freeze-steps 0 --eval-every 5 --eval-limit 16 --log-every 5 --workers 4 --plateau --patience 5 --decay-steps 3 --decay-latest 10'
  { $TRS $TR --out runs/fwft3_dry --init-from $FT $HEADS $EXTRA $DRY --steps 10 &&
    $TRS $TR --out runs/fwft3_dry --init-from $FT $HEADS $EXTRA $DRY --steps 15 --resume &&
    CUDA_VISIBLE_DEVICES=0 python -I $DV runs/fwft3_dry/best.pt lm/fwft3_dry.pkl 8 &&
    $TRS $TR --out runs/fwft3_dry2 --init-omsc runs/fwft3_dry/best.pt $HEADS $DRY --steps 5 --enc-lr 5e-6 --head-lr 1.5e-5 --syl-lr 1.5e-5 --no-state; } > logs/fwft3_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/fwft3_dry.log | tail -n 30 | cut -c1-400; exit 1; }
  grep -E 'init depuis|init omsc|reprise|plafond|arret|EVAL|FIN|audio_brut' logs/fwft3_dry.log | cut -c1-260
  grep -q 'cles 430' logs/fwft3_dry.log || { echo INIT_FONW2V_NON_VERIFIEE; exit 1; }
  grep -q 'reprise pas 10' logs/fwft3_dry.log || { echo REPRISE_NON_VERIFIEE; exit 1; }
  grep -qF 'decroissance forcee (plafond)' logs/fwft3_dry.log || { echo PLAFOND_NON_VERIFIE; exit 1; }
  grep -q 'arret anticipe au pas 15' logs/fwft3_dry.log || { echo ARRET_NON_VERIFIE; exit 1; }
  grep -q 'audio_brut True' logs/fwft3_dry.log || { echo AUDIO_BRUT_NON_VERIFIE; exit 1; }
  grep -q 'init omsc depuis runs/fwft3_dry/best.pt' logs/fwft3_dry.log || { echo INIT_FINITION_NON_VERIFIEE; exit 1; }
  [ $(grep -c 'clips externes' logs/fwft3_dry.log) -eq 2 ] || { echo DONNEES_FINITION_SUSPECTES; exit 1; }
  rm -rf runs/fwft3_dry runs/fwft3_dry2; rm -f lm/fwft3_dry.pkl; touch $O/smoke_ok; echo DRY_OK $(date -u +%H:%M:%S)
fi
if [ ! -e $A1/last.pt ]; then
  $TRS $TR --out $A1 --init-from $FT $HEADS $EXTRA $P1 --resume >> logs/fwft3.log 2>&1 || { echo TRAIN1_KO; grep -v -i warn logs/fwft3.log | tail -n 30 | cut -c1-400; exit 1; }
fi
grep -E 'EVAL|stagnation|plafond|arret|FIN|reprise' logs/fwft3.log | tail -n 20 | cut -c1-300
python3 -I $CMP fwft3 fwft4 > logs/fwft3_compare.log 2>&1; grep -E '^MEILLEUR' logs/fwft3_compare.log
echo FIN_ENTRAINEMENT $(date -u +%H:%M:%S)
if [ ! -e $A2/last.pt ]; then
  [ -e $A2 ] && { echo FINITION_PARTIELLE; exit 1; }
  F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
  [ $F -ge 3 ] || { echo DISQUE_INSUFFISANT_FINITION; exit 1; }
  $TRS $TR --out $A2 --init-omsc $A1/best.pt $HEADS $P2 >> logs/fwft4.log 2>&1 || { echo TRAIN2_KO; grep -v -i warn logs/fwft4.log | tail -n 30 | cut -c1-400; exit 1; }
fi
grep -E 'train |EVAL|stagnation|arret|FIN|init omsc|clips externes|etiquettes' logs/fwft4.log | cut -c1-300
grep -qE 'clips externes|etiquettes corrigees' logs/fwft4.log && { echo DONNEES_EXTRA_FINITION; exit 1; }
python3 -I $CMP fwft3 fwft4 > logs/fwft3_compare.log 2>&1; grep -E '^MEILLEUR|^FINITION' logs/fwft3_compare.log
echo FIN_FINITION $(date -u +%H:%M:%S)
for N in fwft3 fwft4; do
  [ -s lm/val_logprobs_$N.pkl ] || CUDA_VISIBLE_DEVICES=0 python -I $DV runs/$N/best.pt lm/val_logprobs_$N.pkl > logs/dump_val_$N.log 2>&1 || { echo DUMP_KO $N; tail -n 20 logs/dump_val_$N.log; exit 1; }
  head -n 1 logs/dump_val_$N.log | cut -c1-300
  python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl $N=lm/val_logprobs_$N.pkl $O/greedy_$N.json > logs/fwft3_greedy_$N.log 2>&1 || { echo GREEDY_KO $N; tail -n 20 logs/fwft3_greedy_$N.log; exit 1; }
  grep GLOUTON logs/fwft3_greedy_$N.log | cut -c1-900
  [ -s $O/eval_AJ5_$N.json ] || taskset -c 0-13 python -I scripts/eval_lm_boot.py --models a3h=lm/val_logprobs_avgsc3h.pkl,$N=lm/val_logprobs_$N.pkl --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_$N.json > logs/fwft3_eval_$N.log 2>&1 || { echo EVAL_KO $N; tail -n 20 logs/fwft3_eval_$N.log; exit 1; }
  grep -E '^RES|FIN_EVAL' logs/fwft3_eval_$N.log | cut -c1-1500
done
N=fwft4
[ -s $O/nb_$N.pkl ] || taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_$N.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$N.pkl > logs/fwft3_nb_$N.log 2>&1 || { echo NB_KO; tail -n 20 logs/fwft3_nb_$N.log; exit 1; }
[ -s $O/sel_$N.pkl ] || taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$N.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$N.json --dump $O/sel_$N.pkl --procs 12 > logs/fwft3_sel_$N.log 2>&1 || { echo SEL_KO; tail -n 20 logs/fwft3_sel_$N.log; exit 1; }
echo CHOIX $N; grep CHOIX logs/fwft3_sel_$N.log | head -n 1 | cut -c1-1200
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$N.pkl $O/cmp_$N-vs-a3h.json > logs/fwft3_cmp_a3h.log 2>&1
echo CMP $N vs a3h; grep RESUME logs/fwft3_cmp_a3h.log | cut -c1-3000
python -I scripts/cmp_align.py diag_fwft/sel_fwft2.pkl $O/sel_$N.pkl $O/cmp_$N-vs-fwft2.json > logs/fwft3_cmp_fwft2.log 2>&1
echo CMP $N vs fwft2; grep RESUME logs/fwft3_cmp_fwft2.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
du -sh $A1 $A2; df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
