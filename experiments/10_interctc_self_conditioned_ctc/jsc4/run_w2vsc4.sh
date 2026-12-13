#!/bin/bash
# Prolongement de a3h (runs/avgsc3h/best.pt = moyenne w2vsc3 + w2vsch, sans etat d'optimiseur) avec les nouvelles pseudo-etiquettes JML
# (a3h + XLS-R, formule A, marge >= 2, 38 838 clips, 80,8 h) a la place des anciennes (67,3 h) : 2 x 6000 pas.
# Etape 1 : runs/w2vsc4a depuis les poids a3h (--init, optimiseur neuf, echauffement 300 pas).
# Etape 2 : runs/w2vsc4b depuis runs/w2vsc4a/state.pt (modele + optimiseur, comme w2vsc2 -> w2vsc3).
# Reglages de w2vsc3 (taux bas, decroissance sur plateau, arret anticipe). Apres chaque etape : glouton + KenLM AJ_5 + bootstrap contre a3h,
# N-best + verification XLS-R + bootstrap apparie contre a3h, comparaison a pas egal. Sources en lecture seule ; reprise possible.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_w2vsc4; A=runs/w2vsc4a; B=runs/w2vsc4b
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in train_w2vbert_sc2.py dump_val_logprobs_sc.py eval_lm_boot.py greedy_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py compare_sc4.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/avgsc3h/best.pt ] && [ -s diag_jml/jml_extra.csv ] && [ -s diag_jmlpl3h/sel_A/labels_m2.csv ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 20 ] || [ -e $A ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum runs/avgsc3h/best.pt diag_jml/jml_extra.csv diag_jmlpl3h/sel_A/labels_m2.csv diag_unc/full/sel/train_lam12_m2.csv > $O/inputs_sha256.txt
X=$O/extra_jml_pl3h.csv
[ -s $X ] || { cat diag_jml/jml_extra.csv; tail -n +2 diag_jmlpl3h/sel_A/labels_m2.csv; } > $X
NL=$(wc -l < $X); echo LIGNES_EXTRA $NL
[ "$NL" -eq 53023 ] || { echo EXTRA_INATTENDU; exit 1; }
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --ckpt-layers --freeze-steps 0 --enc-lr 1e-5 --head-lr 3e-5 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv $X --sc-taps 8,12,16,20 --sc-weight 0.3 --sc-cond 1 --resume"
TRAIN="--steps 6000 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 3000 --min-steps 2000"
evals(){
  N=$1; R=$2
  [ -s lm/val_logprobs_$N.pkl ] || CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sc.py $R/best.pt lm/val_logprobs_$N.pkl > logs/dump_val_$N.log 2>&1 || { echo DUMP_KO $N; tail -n 20 logs/dump_val_$N.log; return 1; }
  python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl $N=lm/val_logprobs_$N.pkl $O/greedy_$N.json > logs/w2vsc4_greedy_$N.log 2>&1 || { echo GREEDY_KO $N; tail -n 20 logs/w2vsc4_greedy_$N.log; return 1; }
  grep GLOUTON logs/w2vsc4_greedy_$N.log | cut -c1-900
  taskset -c 0-13 python -I scripts/eval_lm_boot.py --models a3h=lm/val_logprobs_avgsc3h.pkl,$N=lm/val_logprobs_$N.pkl --ref a3h --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_$N.json > logs/w2vsc4_eval_$N.log 2>&1 || { echo EVAL_KO $N; tail -n 20 logs/w2vsc4_eval_$N.log; return 1; }
  grep -E '^RES|FIN_EVAL' logs/w2vsc4_eval_$N.log | cut -c1-1500
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_$N.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_$N.pkl > logs/w2vsc4_nb_$N.log 2>&1 || { echo NB_KO $N; return 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_$N.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_$N.json --dump $O/sel_$N.pkl --procs 12 > logs/w2vsc4_sel_$N.log 2>&1 || { echo SEL_KO $N; return 1; }
  echo CHOIX $N; grep CHOIX logs/w2vsc4_sel_$N.log | head -n 1 | cut -c1-1200
  python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_$N.pkl $O/cmp_$N-vs-a3h.json > logs/w2vsc4_cmp_$N.log 2>&1
  echo CMP $N vs a3h; grep RESUME logs/w2vsc4_cmp_$N.log | cut -c1-3000
  echo FIN_EVAL_ETAPE $N $(date -u +%H:%M:%S)
}
if [ ! -e $A ]; then
  torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc2.py --out runs/w2vsc4_dry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON --init runs/avgsc3h/best.pt --seed 20261207 > logs/w2vsc4_dry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/w2vsc4_dry.log; exit 1; }
  grep -E 'init depuis|clips externes|etiquettes corrigees|sc_taps|train |pas (1|5|10) |EVAL|FIN' logs/w2vsc4_dry.log | cut -c1-300
  grep -q 'init depuis runs/avgsc3h/best.pt' logs/w2vsc4_dry.log || { echo INIT_NON_VERIFIEE; exit 1; }
  grep -q 'clips externes 53017' logs/w2vsc4_dry.log || { echo EXTRA_NON_VERIFIE; exit 1; }
  rm -rf runs/w2vsc4_dry; echo DRY_OK $(date -u +%H:%M:%S)
fi
if [ ! -e $A/last.pt ]; then
  torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc2.py --out $A $TRAIN $COMMON --init runs/avgsc3h/best.pt --seed 20261207 >> logs/w2vsc4a.log 2>&1 || { echo TRAIN_A_KO; tail -n 30 logs/w2vsc4a.log; exit 1; }
fi
grep -E 'EVAL|stagnation|arret|FIN|init depuis|reprise' logs/w2vsc4a.log | cut -c1-300
echo FIN_TRAIN_A $(date -u +%H:%M:%S)
evals w2vsc4a $A || exit 1
python3 -I scripts/compare_sc4.py > logs/w2vsc4_compare.log 2>&1; cat logs/w2vsc4_compare.log
if [ ! -e $B/last.pt ]; then
  torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sc2.py --out $B $TRAIN $COMMON --init-state $A/state.pt --seed 20261208 >> logs/w2vsc4b.log 2>&1 || { echo TRAIN_B_KO; tail -n 30 logs/w2vsc4b.log; exit 1; }
fi
grep -q "init etat $A/state.pt" logs/w2vsc4b.log || { echo INIT_B_NON_VERIFIEE; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|init etat|reprise' logs/w2vsc4b.log | cut -c1-300
echo FIN_TRAIN_B $(date -u +%H:%M:%S)
evals w2vsc4b $B || exit 1
python3 -I scripts/compare_sc4.py > logs/w2vsc4_compare.log 2>&1; cat logs/w2vsc4_compare.log
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
