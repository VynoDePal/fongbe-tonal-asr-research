#!/bin/bash
# Test syllabes sans tons / caracteres : depuis runs/w2vsc2/state.pt, branche syllabes sans tons aux couches 8 et 16 (tete + reinjection
# dediees, reinjection initialisee a zero) en plus des brouillons caracteres 8/12/16/20 ; memes reglages et meme graine que w2vsc3 (temoin).
# Puis glouton, KenLM AJ_5, verification XLS-R, bootstrap contre w2vsc3 et w2vsc2. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_sylh; OUT=runs/w2vsch
[ -e $OUT ] && { echo DEJA_PRESENT; exit 1; }
pgrep -f torchrun > /dev/null && { echo ENTRAINEMENT_ACTIF; exit 1; }
pgrep -f 'python -I scripts' > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
for f in train_w2vbert_sc2.py dump_val_logprobs_sc.py eval_lm_boot.py wnb_prepare.py sel_avg70_v.py cmp_align.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/w2vsc2/state.pt ] && [ -s lm/val_logprobs_w2vsc3.pkl ] && [ -s diag_w2vsc3/sel_sc3_AJ.pkl ] && [ -s diag_w2vsc2/sel_sc2_AJ.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O
[ -e scripts/train_w2vbert_sch.py ] || python3 -I scripts/patch_train_sch.py || { echo PATCH_KO; exit 1; }
[ -e scripts/dump_val_logprobs_sch.py ] || python3 -I scripts/patch_dump_sch.py || { echo PATCH_DUMP_KO; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 12 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum runs/w2vsc2/best.pt runs/w2vsc2/state.pt runs/w2vsc3/best.pt > $O/inputs_sha256.txt
python3 -I scripts/build_syl_vocab.py $O/syl_vocab.json > logs/sylh_vocab.log 2>&1 || { echo VOCAB_KO; tail -n 20 logs/sylh_vocab.log; exit 1; }
grep VOCAB_SYL logs/sylh_vocab.log
CUDA_VISIBLE_DEVICES=0 python -I scripts/test_scctc_h.py $O/syl_vocab.json > logs/test_scctc_h.log 2>&1 || { echo TESTS_KO; grep -vi warn logs/test_scctc_h.log | tail -n 30; exit 1; }
grep -E '^(ecart|T[0-9]|TESTS)' logs/test_scctc_h.log
COMMON="--max-sec 90 --ckpt-layers --freeze-steps 0 --enc-lr 1e-5 --head-lr 3e-5 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --sc-taps 8,12,16,20 --sc-weight 0.3 --sc-cond 1 --syl-taps 8,16 --syl-weight 0.15 --syl-lr 5e-4 --syl-vocab $O/syl_vocab.json --init-state runs/w2vsc2/state.pt --resume --seed 20261206"
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sch.py --out runs/w2vsch_dry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/w2vsch_dry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/w2vsch_dry.log; exit 1; }
grep -E 'init etat|cles nouvelles|groupe syllabes|syllabes vocab|syl_taps|pas (1|5|10) |EVAL|FIN' logs/w2vsch_dry.log | cut -c1-320
python3 -I scripts/check_dry_sch.py logs/w2vsch_dry.log || { echo DRY_NON_VERIFIE; exit 1; }
rm -rf runs/w2vsch_dry; echo DRY_OK $(date -u +%H:%M:%S)
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_sch.py --out $OUT --steps 6000 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 3000 --min-steps 2000 $COMMON >> logs/w2vsch.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/w2vsch.log; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|init etat|reprise' logs/w2vsch.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_sch.py $OUT/best.pt lm/val_logprobs_w2vsch.pkl > logs/dump_val_w2vsch.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2vsch.log; exit 1; }
echo FIN_DUMP $(date -u +%H:%M:%S)
M=sc2=lm/val_logprobs_w2vsc2.pkl,sc3=lm/val_logprobs_w2vsc3.pkl,sch=lm/val_logprobs_w2vsch.pkl
python3 -I scripts/greedy_boot.py sc3 sc2=lm/val_logprobs_w2vsc2.pkl sc3=lm/val_logprobs_w2vsc3.pkl sch=lm/val_logprobs_w2vsch.pkl $O/greedy_vs_sc3.json > logs/sylh_greedy_sc3.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/sylh_greedy_sc3.log; exit 1; }
grep GLOUTON logs/sylh_greedy_sc3.log | cut -c1-900
python3 -I scripts/greedy_boot.py sc2 sc2=lm/val_logprobs_w2vsc2.pkl sch=lm/val_logprobs_w2vsch.pkl $O/greedy_vs_sc2.json > logs/sylh_greedy_sc2.log 2>&1 || { echo GREEDY2_KO; exit 1; }
grep 'GLOUTON sch' logs/sylh_greedy_sc2.log | cut -c1-900
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models $M --ref sc3 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_sc3.json > logs/sylh_eval_sc3.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/sylh_eval_sc3.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/sylh_eval_sc3.log | cut -c1-1500
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models sc2=lm/val_logprobs_w2vsc2.pkl,sch=lm/val_logprobs_w2vsch.pkl --ref sc2 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5_vs_sc2.json > logs/sylh_eval_sc2.log 2>&1 || { echo EVAL2_KO; exit 1; }
grep -E '^RES sch' logs/sylh_eval_sc2.log | cut -c1-1500
taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_w2vsch.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_sch_AJ.pkl > logs/sylh_nb_val.log 2>&1 || { echo NB_KO; exit 1; }
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_sch_AJ.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_sch_AJ.json --dump $O/sel_sch_AJ.pkl --procs 12 > logs/sylh_sel_val.log 2>&1 || { echo SEL_KO; exit 1; }
grep CHOIX logs/sylh_sel_val.log | head -n 1 | cut -c1-1200
python -I scripts/cmp_align.py diag_w2vsc3/sel_sc3_AJ.pkl $O/sel_sch_AJ.pkl $O/cmp_sch_vs_sc3.json > logs/sylh_cmp_sc3.log 2>&1
echo CMP sch vs sc3; grep RESUME logs/sylh_cmp_sc3.log | cut -c1-3000
python -I scripts/cmp_align.py diag_w2vsc2/sel_sc2_AJ.pkl $O/sel_sch_AJ.pkl $O/cmp_sch_vs_sc2.json > logs/sylh_cmp_sc2.log 2>&1
echo CMP sch vs sc2; grep RESUME logs/sylh_cmp_sc2.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
