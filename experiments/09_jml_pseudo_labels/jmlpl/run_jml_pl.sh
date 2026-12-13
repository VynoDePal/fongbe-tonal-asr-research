#!/bin/bash
# Clips JML non transcrits (208 h) : telechargement verifie, recouvrement avec le test et la validation Zindi (arret si le test est touche),
# pseudo-etiquettes w2vjml_ext + KenLM AJ_5 verifiees par le CTC 1B, reprise de w2v-BERT (6000 pas au plus, arret sur plateau),
# puis evaluation KenLM AJ_5 + bootstrap et systeme A (verification XLS-R) contre w2vjml_ext sur la meme validation.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_jmlpl; mkdir -p $O logs
[ -e runs/w2vpl ] && { echo DEJA_PRESENT; exit 1; }
sha256sum runs/w2vjml_ext/best.pt runs/c1b/best.pt > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
bash scripts/jml_unt_fetch.sh > logs/jml_unt_fetch.log 2>&1 || { echo FETCH_KO; tail -n 6 logs/jml_unt_fetch.log; exit 1; }
grep -E 'SHA_OK|wav_extraits' logs/jml_unt_fetch.log
taskset -c 0-13 python3 -I scripts/jml_unt_overlap.py > logs/jml_unt_overlap.log 2>&1 || { echo OVERLAP_KO; tail -n 20 logs/jml_unt_overlap.log; exit 1; }
grep -E '^(jml|test|validation|fiable|religieux|incertain)' logs/jml_unt_overlap.log | cut -c1-700
python3 -I -c "import json,sys;o=json.load(open('$O/overlap.json'))['sets']['test'];sys.exit(0 if o['audio_identique']==0 and o['quasi_doublons_corr095']==0 else 4)" || { echo RECOUVREMENT_TEST_ARRET; exit 1; }
echo TEST_SANS_RECOUVREMENT $(date -u +%H:%M:%S)
SM=$O/smoke; mkdir -p $SM; head -n 41 $O/unt_candidates.csv > $SM/c.csv
{ python -I scripts/jml_unt_dump_w2v.py --csv $SM/c.csv --ckpt runs/w2vjml_ext/best.pt --outdir $SM/lp --gpu 0 --parts 1 --shards 2 --workers 2 &&
  python -I scripts/jml_unt_dump_c1b.py --csv $SM/c.csv --outdir $SM/lp_c1b --gpu 0 --parts 1 --shards 2 --workers 2 &&
  python -I scripts/unc_nbest.py --lpdir $SM/lp --outdir $SM/nb --shards 2 --procs 4 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt &&
  python -I scripts/jml_unt_select.py --nbdir $SM/nb --c1bdir $SM/lp_c1b --csv $SM/c.csv --outdir $SM/sel --shards 2 --procs 4; } > logs/jmlpl_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 30 logs/jmlpl_smoke.log; exit 1; }
grep RESUME logs/jmlpl_smoke.log | cut -c1-900; echo SMOKE_OK $(date -u +%H:%M:%S)
P=""
for g in 0 1; do python -I scripts/jml_unt_dump_w2v.py --csv $O/unt_candidates.csv --ckpt runs/w2vjml_ext/best.pt --outdir $O/lp --gpu $g --parts 2 --workers 3 > logs/jmlpl_dump$g.log 2>&1 & P="$P $!"; done
taskset -c 6-15 python -I scripts/unc_nbest.py --lpdir $O/lp --outdir $O/nb --procs 8 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --wait > logs/jmlpl_nbest.log 2>&1 &
NB=$!
for p in $P; do wait $p || { echo DUMP_W2V_KO; kill $NB; exit 1; }; done
echo FIN_DUMP_W2V $(date -u +%H:%M:%S)
P=""
for g in 0 1; do python -I scripts/jml_unt_dump_c1b.py --csv $O/unt_candidates.csv --outdir $O/lp_c1b --gpu $g --parts 2 --workers 3 > logs/jmlpl_c1b$g.log 2>&1 & P="$P $!"; done
for p in $P; do wait $p || { echo DUMP_C1B_KO; kill $NB; exit 1; }; done
echo FIN_DUMP_C1B $(date -u +%H:%M:%S)
wait $NB || { echo NBEST_KO; tail -n 20 logs/jmlpl_nbest.log; exit 1; }
grep FIN_NBEST logs/jmlpl_nbest.log
taskset -c 0-13 python3 -I scripts/jml_unt_select.py --nbdir $O/nb --c1bdir $O/lp_c1b --csv $O/unt_candidates.csv --outdir $O/sel --procs 12 > logs/jmlpl_select.log 2>&1 || { echo SELECT_KO; tail -n 20 logs/jmlpl_select.log; exit 1; }
grep -E 'RESUME|FIN_SELECT' logs/jmlpl_select.log | cut -c1-2500
{ cat diag_jml/jml_extra.csv; tail -n +2 $O/sel/labels_m2.csv; } > $O/extra_jml_pl.csv
echo LIGNES_EXTRA $(wc -l < $O/extra_jml_pl.csv)
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 12 ] || { echo DISQUE_INSUFFISANT; exit 1; }
COMMON="--freeze-steps 0 --max-sec 90 --ckpt-layers --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv $O/extra_jml_pl.csv --init runs/w2vjml_ext/best.pt --seed 20261203"
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_jml.py --out runs/w2vpl_dry --steps 10 --enc-lr 1e-5 --head-lr 3e-5 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/w2vpl_dry.log 2>&1 || { echo DRY_KO; tail -n 30 logs/w2vpl_dry.log; exit 1; }
grep -E 'externes|corrigees|train |EVAL|FIN' logs/w2vpl_dry.log | cut -c1-300
rm -rf runs/w2vpl_dry; echo DRY_OK $(date -u +%H:%M:%S)
torchrun --standalone --nproc_per_node 2 scripts/train_w2vbert_jml.py --out runs/w2vpl --steps 6000 --enc-lr 1e-5 --head-lr 3e-5 --warmup 300 --eval-every 1000 --log-every 100 --workers 6 --plateau --patience 2 --decay-steps 3000 --min-steps 2000 $COMMON > logs/w2vpl.log 2>&1 || { echo TRAIN_KO; tail -n 30 logs/w2vpl.log; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN' logs/w2vpl.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 python -I scripts/dump_val_logprobs_w2v.py runs/w2vpl/best.pt lm/val_logprobs_w2vpl.pkl > logs/dump_val_w2vpl.log 2>&1 || { echo DUMP_VAL_KO; tail -n 20 logs/dump_val_w2vpl.log; exit 1; }
taskset -c 0-13 python -I scripts/eval_lm_boot.py --models jmlx=lm/val_logprobs_w2vjmlx.pkl,pl=lm/val_logprobs_w2vpl.pkl --ref jmlx --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 14 --out $O/eval_AJ5.json > logs/jmlpl_eval_AJ5.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/jmlpl_eval_AJ5.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/jmlpl_eval_AJ5.log | cut -c1-1500
taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_w2vpl.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_pl_AJ.pkl > logs/jmlpl_nb_val.log 2>&1 || { echo NB_VAL_KO; exit 1; }
taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb $O/nb_pl_AJ.pkl --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd 0.4615 --out $O/sel_pl_AJ.json --dump $O/sel_pl_AJ.pkl --procs 12 > logs/jmlpl_sel_val.log 2>&1 || { echo SEL_VAL_KO; exit 1; }
python -I scripts/cmp_align.py diag_jml/sel_jmlx_AJ.pkl $O/sel_pl_AJ.pkl $O/cmp_pl_vs_jmlx.json > logs/jmlpl_cmp.log 2>&1
grep RESUME logs/jmlpl_cmp.log | cut -c1-3000
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
