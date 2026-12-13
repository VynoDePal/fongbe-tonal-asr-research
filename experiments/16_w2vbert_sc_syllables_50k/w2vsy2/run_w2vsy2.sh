#!/bin/bash
# Prolongement de w2vsy (SC-CTC + brouillons syllabes) depuis runs/w2vsy/state.pt (pas 30000, modele + optimiseur + tete syllabes).
# Taux 5 fois plus bas que w2vsy (encodeur 1e-5, tetes 3e-5), nouvel ordre des donnees (graine 20261207), 12 000 pas au plus :
# echauffement 300 pas, palier, puis decroissance lineaire sur 6000 pas a partir du pas 6000 (plus tot si 3 evaluations sans gain
# apres le pas 4000). Relancable : reprise depuis runs/w2vsy2/state.pt. Puis log-probabilites de validation, glouton, KenLM AJ_5
# et verification XLS-R avec bootstrap contre w2vsy et a3h. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_w2vsy2; OUT=runs/w2vsy2
ps aux | grep -q '[t]rain_w2vbert' && { echo ENTRAINEMENT_ACTIF; exit 1; }
[ -e $OUT ] && [ ! -e $OUT/state.pt ] && { echo DEJA_PRESENT_SANS_ETAT; exit 1; }
for f in train_w2vbert_sch.py patch_train_sy2.py dump_val_logprobs_sch.py greedy_boot.py eval_lm_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/w2vsy/state.pt ] && [ -s lm/val_logprobs_w2vsy.pkl ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s diag_w2vsy/sel_w2vsy.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O logs
[ -e scripts/train_w2vbert_sy2.py ] || python3 -I scripts/patch_train_sy2.py || { echo PATCH_KO; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 12 ] || [ -e $OUT/state.pt ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum runs/w2vsy/best.pt runs/w2vsy/state.pt diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --ckpt-layers --freeze-steps 0 --enc-lr 1e-5 --head-lr 3e-5 --syl-lr 3e-5 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --sc-taps 8,16 --sc-weight 0.3 --sc-cond 1 --syl-taps 4,12,20 --syl-weight 0.15 --syl-vocab diag_sylh/syl_vocab.json --init-state runs/w2vsy/state.pt --resume --seed 20261207"
if [ ! -e $OUT/state.pt ]; then
  [ -e runs/w2vsy2_dry ] && { echo DRY_DEJA_PRESENT; exit 1; }
  torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sy2.py --out runs/w2vsy2_dry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/w2vsy2_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/w2vsy2_dry.log | tail -n 30; exit 1; }
  grep -E 'init etat|cles nouvelles|groupe syllabes|syl_taps|sc_taps|train |pas (1|5|10) |EVAL|FIN' logs/w2vsy2_dry.log | cut -c1-320
  python3 -I -c "import re,sys;t=open('logs/w2vsy2_dry.log').read();m=re.findall(r\"EVAL pas 10 general \{'score': ([0-9.]+)\",t);print('SCORE_DRY',m);sys.exit(0 if 'init etat' in t and 'repris' in t and m and float(m[0])<0.4 else 1)" || { echo INIT_NON_VERIFIEE; exit 1; }
  rm -rf runs/w2vsy2_dry; echo DRY_OK $(date -u +%H:%M:%S)
fi
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sy2.py --out $OUT --steps 12000 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 3 --decay-steps 6000 --min-steps 4000 $COMMON >> logs/w2vsy2.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/w2vsy2.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|init etat|reprise' logs/w2vsy2.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sch.py $OUT/best.pt lm/val_logprobs_w2vsy2.pkl > logs/dump_val_w2vsy2.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2vsy2.log; exit 1; }
python3 -I scripts/greedy_boot.py sy sy=lm/val_logprobs_w2vsy.pkl a3h=lm/val_logprobs_avgsc3h.pkl sy2=lm/val_logprobs_w2vsy2.pkl $O/greedy_vs_w2vsy.json > logs/w2vsy2_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/w2vsy2_greedy.log; exit 1; }
grep GLOUTON logs/w2vsy2_greedy.log | cut -c1-900
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models sy=lm/val_logprobs_w2vsy.pkl,a3h=lm/val_logprobs_avgsc3h.pkl,sy2=lm/val_logprobs_w2vsy2.pkl --ref sy --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_w2vsy.json > logs/w2vsy2_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/w2vsy2_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/w2vsy2_eval.log | cut -c1-1500
taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_w2vsy2.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_w2vsy2.pkl > logs/w2vsy2_nb.log 2>&1 || { echo NB_KO; exit 1; }
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_w2vsy2.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_w2vsy2.json --dump $O/sel_w2vsy2.pkl --procs 12 > logs/w2vsy2_sel.log 2>&1 || { echo SEL_KO; exit 1; }
grep CHOIX logs/w2vsy2_sel.log | head -n 1 | cut -c1-1200
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_w2vsy2.pkl $O/cmp_w2vsy2-vs-a3h.json > logs/w2vsy2_cmp_a3h.log 2>&1
echo CMP sy2 vs a3h; grep RESUME logs/w2vsy2_cmp_a3h.log | cut -c1-3000
python -I scripts/cmp_align.py diag_w2vsy/sel_w2vsy.pkl $O/sel_w2vsy2.pkl $O/cmp_w2vsy2-vs-w2vsy.json > logs/w2vsy2_cmp_sy.log 2>&1
echo CMP sy2 vs sy; grep RESUME logs/w2vsy2_cmp_sy.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
