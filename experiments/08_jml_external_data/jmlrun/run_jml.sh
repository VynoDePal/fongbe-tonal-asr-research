#!/bin/bash
# Reprise d'avg70 avec les clips JML nouveaux (6000 pas, protocole w2vc12), modeles de langue A+JML et FULL+JML,
# evaluation KenLM + bootstrap, puis systeme A (verification XLS-R INT8) sur les N-best et bootstrap contre le systeme A.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_jml
for d in runs/w2vjml runs/jdry; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
sha256sum runs/w2vavg70/best.pt lm/A_5.bin lm/FULL_5.bin lm/val_logprobs_w2vavg70.pkl lm/val_logprobs_xlsr_ext_int8.pkl diag_unc/selv_xlsr8.pkl diag_unc/full/sel/train_lam12_m2.csv diag_wnb/nb_all.pkl diag_wnb/nb_1000.pkl > diag_jml/inputs_sha.txt
echo SHA_ENTREES_ENREGISTREES
python3 -I scripts/jml_prepare.py > logs/jml_prepare.log 2>&1 || { echo PREP_KO; tail -n 20 logs/jml_prepare.log; exit 1; }
cat logs/jml_prepare.log
python3 -I scripts/patch_jml_w2v.py || { echo PATCH_KO; exit 1; }
taskset -c 14,15 python3 -I scripts/build_lm_jml.py > logs/jml_lm.log 2>&1 &
PLM=$!
COMMON='--enc-lr 3e-5 --head-lr 1e-4 --freeze-steps 0 --max-sec 90 --ckpt-layers --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jml/jml_extra.csv --init runs/w2vavg70/best.pt'
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_jml.py --out runs/jdry --steps 10 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/jdry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/jdry.log; exit 1; }
grep -E 'etiquettes|clips externes|train |controle|EVAL|FIN' logs/jdry.log | cut -c1-400
rm -r runs/jdry
echo DRY_OK
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_jml.py --out runs/w2vjml --steps 6000 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 $COMMON > logs/w2vjml.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/w2vjml.log; exit 1; }
grep -E 'EVAL|FIN' logs/w2vjml.log | cut -c1-400
wait $PLM; echo FIN_LM rc=$?
cat logs/jml_lm.log
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/w2vjml/best.pt lm/val_logprobs_w2vjml.pkl > logs/dump_val_w2vjml.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/dump_val_w2vjml.log; exit 1; }
echo FIN_DUMP
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models avg70=lm/val_logprobs_w2vavg70.pkl,jml=lm/val_logprobs_w2vjml.pkl --ref avg70 --procs 14 --out diag_jml/eval_A5.json > logs/jml_eval_A5.log 2>&1 || { echo EVAL_A5_KO; tail -n 20 logs/jml_eval_A5.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/jml_eval_A5.log
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models avg70=lm/val_logprobs_w2vavg70.pkl,jml=lm/val_logprobs_w2vjml.pkl --ref avg70 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out diag_jml/eval_AJ5.json > logs/jml_eval_AJ5.log 2>&1 || { echo EVAL_AJ5_KO; tail -n 20 logs/jml_eval_AJ5.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/jml_eval_AJ5.log
for C in 'jml lm/val_logprobs_w2vjml.pkl A' 'avg70 lm/val_logprobs_w2vavg70.pkl AJ' 'jml lm/val_logprobs_w2vjml.pkl AJ'; do
  set -- $C; T=$1_$3
  taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl $2 --lm lm/$3_5.bin --uni lm/$3.unigrams.txt --all --beams 32 --K 16 --procs 14 --out diag_jml/nb_$T.pkl > logs/jml_nb_$T.log 2>&1 || { echo NB_KO $T; tail -n 20 logs/jml_nb_$T.log; exit 1; }
  taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_jml/nb_$T.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out diag_jml/sel_$T.json --dump diag_jml/sel_$T.pkl --procs 12 > logs/jml_sel_$T.log 2>&1 || { echo SEL_KO $T; tail -n 20 logs/jml_sel_$T.log; exit 1; }
  python -I scripts/cmp_align.py diag_unc/selv_xlsr8.pkl diag_jml/sel_$T.pkl diag_jml/cmp_$T.json > logs/jml_cmp_$T.log 2>&1
  grep RESUME logs/jml_cmp_$T.log | cut -c1-3000
done
sha256sum -c diag_jml/inputs_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
