#!/bin/bash
# Piste 1 (recette du 2e WAXAL) : passe a taux faible depuis a3h (runs/avgsc3h/best.pt) sur les donnees propres seules
# (Train_reliable hors voix de validation + Train_religious hors livre JDG) : aucune pseudo-etiquette, aucune incertaine, aucun JML.
# Taux moitie de w2vsc4 (enc 5e-6, tete 1.5e-5), 4000 pas max, plateau + arret anticipe. Puis glouton + KenLM AJ_5 + bootstrap,
# N-best + verification XLS-R + bootstrap apparie face a a3h. Sources en lecture seule ; reprise possible.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_clean; A=runs/w2vclean
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in train_w2vbert_sc2.py dump_val_logprobs_sc.py eval_lm_boot.py greedy_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/avgsc3h/best.pt ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s lm/AJ_5.bin ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 15 ] || [ -e $A ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum runs/avgsc3h/best.pt lm/val_logprobs_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl lm/AJ_5.bin > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --ckpt-layers --freeze-steps 0 --enc-lr 5e-6 --head-lr 1.5e-5 --sc-taps 8,12,16,20 --sc-weight 0.3 --sc-cond 1 --resume"
TRAIN="--steps 4000 --warmup 200 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 1 --decay-steps 2000 --min-steps 1000"
evals(){
  N=$1; R=$2
  [ -s lm/val_logprobs_$N.pkl ] || CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py $R/best.pt lm/val_logprobs_$N.pkl > logs/dump_val_$N.log 2>&1 || { echo DUMP_KO $N; tail -n 20 logs/dump_val_$N.log; return 1; }
  python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl $N=lm/val_logprobs_$N.pkl $O/greedy_$N.json > logs/clean_greedy_$N.log 2>&1 || { echo GREEDY_KO $N; tail -n 20 logs/clean_greedy_$N.log; return 1; }
  grep GLOUTON logs/clean_greedy_$N.log | cut -c1-900
  taskset -c 0-13 python -I scripts/eval_lm_boot.py --models a3h=lm/val_logprobs_avgsc3h.pkl,$N=lm/val_logprobs_$N.pkl --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_$N.json > logs/clean_eval_$N.log 2>&1 || { echo EVAL_KO $N; tail -n 20 logs/clean_eval_$N.log; return 1; }
  grep -E '^RES|FIN_EVAL' logs/clean_eval_$N.log | cut -c1-1500
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_$N.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$N.pkl > logs/clean_nb_$N.log 2>&1 || { echo NB_KO $N; return 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$N.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$N.json --dump $O/sel_$N.pkl --procs 12 > logs/clean_sel_$N.log 2>&1 || { echo SEL_KO $N; return 1; }
  echo CHOIX $N; grep CHOIX logs/clean_sel_$N.log | head -n 1 | cut -c1-1200
  python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$N.pkl $O/cmp_$N-vs-a3h.json > logs/clean_cmp_$N.log 2>&1
  echo CMP $N vs a3h; grep RESUME logs/clean_cmp_$N.log | cut -c1-3000
  echo FIN_EVAL_ETAPE $N $(date -u +%H:%M:%S)
}
if [ ! -e $A ]; then
  torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc2.py --out runs/w2vclean_dry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON --init runs/avgsc3h/best.pt --seed 20261208 > logs/w2vclean_dry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/w2vclean_dry.log; exit 1; }
  grep -E 'init depuis|clips externes|etiquettes corrigees|sc_taps|train |pas (1|5|10) |EVAL|FIN' logs/w2vclean_dry.log | cut -c1-300
  grep -q 'init depuis runs/avgsc3h/best.pt' logs/w2vclean_dry.log || { echo INIT_NON_VERIFIEE; exit 1; }
  grep -qE 'clips externes|etiquettes corrigees' logs/w2vclean_dry.log && { echo DONNEES_EXTRA_INATTENDUES; exit 1; }
  rm -rf runs/w2vclean_dry; echo DRY_OK $(date -u +%H:%M:%S)
fi
if [ ! -e $A/last.pt ]; then
  torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc2.py --out $A $TRAIN $COMMON --init runs/avgsc3h/best.pt --seed 20261208 >> logs/w2vclean.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/w2vclean.log; exit 1; }
fi
grep -E 'train |EVAL|stagnation|arret|FIN|init depuis|reprise' logs/w2vclean.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
evals w2vclean $A || exit 1
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
