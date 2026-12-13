#!/bin/bash
# Suite de run_fwft.sh (arrete au pas 18 000) : la phase 1 finit au pas 20 000 avec le taux encore au maximum (aucune stagnation).
# On attend sa fin, puis on reprend runs/fwft1/state.pt avec une decroissance lineaire forcee de 20 000 a 24 000 (memes donnees),
# puis phase 2 (taux faible, donnees propres) depuis le meilleur de la phase 1 et evaluation KenLM AJ_5 + XLS-R + bootstrap face a a3h.
set -u
C=/workspace/fonw2v/code_r7
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
O=diag_fwft; A1=runs/fwft1; A2=runs/fwft2
FT=/workspace/fonw2v/runs/stage3/ckpt_step005000/state.pt
TR=$C/downstream/asr/fw_train_ft.py; DV=$C/downstream/asr/fw_dump_val.py; CMP=$C/downstream/asr/fw_compare.py
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in $TR $DV $CMP; do [ -f $f ] || { echo ABSENT $f; exit 1; }; done
echo ATTENTE_FIN_PHASE1 $(date -u +%H:%M:%S)
while pgrep -f '[f]w_train_ft.py --out runs/fwft1' > /dev/null; do sleep 60; done
[ -s $A1/last.pt ] && [ -s $A1/state.pt ] || { echo PHASE1_INCOMPLETE; exit 1; }
grep -q '"step": 20000' $A1/metrics.jsonl || { echo PAS_20000_ABSENT; exit 1; }
echo FIN_PHASE1_TAUX_MAX $(date -u +%H:%M:%S)
HEADS="--syl-vocab diag_sylh/syl_vocab.json --sc-taps 8,16 --sc-weight 0.3 --sc-cond 1 --syl-taps 4,12,20 --syl-weight 0.15 --no-norm --eff-batches 2 --max-sec 90"
EXTRA="--extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv"
D1="--steps 24000 --warmup 500 --freeze-steps 500 --enc-lr 5e-5 --head-lr 5e-4 --syl-lr 5e-4 --plateau --patience 2 --decay-steps 4000 --decay-from 20000 --min-steps 6000 --eval-every 1000 --log-every 100 --workers 6 --seed 20261206"
P2="--steps 4000 --warmup 200 --freeze-steps 0 --enc-lr 5e-6 --head-lr 1.5e-5 --syl-lr 1.5e-5 --plateau --patience 1 --decay-steps 2000 --min-steps 1000 --eval-every 1000 --log-every 100 --workers 6 --seed 20261208"
TRS="torchrun --standalone --nproc_per_node 2"
if [ ! -e $O/decay_done ]; then
  F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
  [ "$F" -ge 6 ] || { echo DISQUE_INSUFFISANT_DECROISSANCE; exit 1; }
  $TRS $TR --out $A1 --init-from $FT $HEADS $EXTRA $D1 --resume >> logs/fwft1.log 2>&1 || { echo DECROISSANCE_KO; grep -v -i warn logs/fwft1.log | tail -n 30 | cut -c1-400; exit 1; }
  grep -q "decroissance forcee" logs/fwft1.log || { echo DECROISSANCE_NON_VERIFIEE; exit 1; }
  touch $O/decay_done
fi
grep -E "EVAL|stagnation|arret|FIN|reprise|decroissance forcee" logs/fwft1.log | tail -n 12 | cut -c1-300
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
