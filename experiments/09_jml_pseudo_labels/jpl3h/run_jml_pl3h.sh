#!/bin/bash
# Pseudo-etiquettes a3h des clips JML non transcrits deja filtres contre le test (diag_jmlpl/unt_candidates.csv, 88 488 clips, 192,6 h) :
# log-probabilites FP32 a3h et XLS-R prolonge sur GPU, N-best a3h + KenLM AJ_5 (alpha/beta du systeme a3h), selection par
# score CTC a3h + a*KenLM + b*mots + w*CTC XLS-R, seuils de marge. Formule A = poids du premier passage (0,5 / 0 / 0,75),
# formule B = reglage XLS-R de a3h (1,0 / 2,0 / 1,5). Calibration prealable des marges sur la validation. Aucun entrainement.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_jmlpl3h; mkdir -p $O logs
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
C=diag_jmlpl/unt_candidates.csv
sha256sum runs/avgsc3h/best.pt runs/xlsr_ext/best.pt $C diag_jmlpl/sel/labels_m2.csv diag_jmlpl/sel/sel_all.pkl > $O/inputs_sha256.txt
read AL BE < <(python3 -I -c "import json;c=json.load(open('system_avgsc3h_full/lm.json'));print(c['alpha'],c['beta'])")
echo DEBUT $(date -u +%H:%M:%S) alpha $AL beta $BE
CFGS="A:0.5:0:0.75 B:1.0:2.0:1.5"
V=$O/val; mkdir -p $V
{ python3 -I scripts/val_to_shards.py lm/val_logprobs_avgsc3h.pkl $V/lp 4 $V/val.csv &&
  python3 -I scripts/val_to_shards.py lm/val_logprobs_xlsr_ext.pkl $V/lp_x 4 &&
  taskset -c 0-13 python -I scripts/unc_nbest.py --lpdir $V/lp --outdir $V/nb --shards 4 --procs 14 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --alpha $AL --beta $BE; } > logs/jpl3h_val.log 2>&1 || { echo VAL_KO; tail -n 20 logs/jpl3h_val.log; exit 1; }
for c in $CFGS; do IFS=: read N CA CB CW <<< "$c"
  taskset -c 0-13 python3 -I scripts/jml_unt_select.py --nbdir $V/nb --c1bdir $V/lp_x --csv $V/val.csv --outdir $V/sel_$N --shards 4 --procs 12 --a $CA --b $CB --wc1b $CW --margins 0,1,2,3,4 > logs/jpl3h_val_sel_$N.log 2>&1 || { echo VAL_SEL_KO $N; tail -n 20 logs/jpl3h_val_sel_$N.log; exit 1; }
done
python3 -I scripts/pl_calib.py --nbdir $V/nb --sels A=$V/sel_A,B=$V/sel_B --out $V/calib.json > logs/jpl3h_calib.log 2>&1 || { echo CALIB_KO; tail -n 20 logs/jpl3h_calib.log; exit 1; }
grep RES logs/jpl3h_calib.log | cut -c1-3000; echo CALIB_OK $(date -u +%H:%M:%S)
SM=$O/smoke; mkdir -p $SM; head -n 41 $C > $SM/c.csv
{ python -I scripts/jml_unt_dump_m.py --kind sc --csv $SM/c.csv --outdir $SM/lp --gpu 0 --parts 1 --shards 2 --workers 2 &&
  python -I scripts/jml_unt_dump_m.py --kind xlsr --csv $SM/c.csv --outdir $SM/lp_x --gpu 0 --parts 1 --shards 2 --workers 2 &&
  python -I scripts/unc_nbest.py --lpdir $SM/lp --outdir $SM/nb --shards 2 --procs 4 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --alpha $AL --beta $BE &&
  python3 -I scripts/jml_unt_select.py --nbdir $SM/nb --c1bdir $SM/lp_x --csv $SM/c.csv --outdir $SM/sel --shards 2 --procs 4 --a 1.0 --b 2.0 --wc1b 1.5; } > logs/jpl3h_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 30 logs/jpl3h_smoke.log; exit 1; }
grep -E '^kind|RESUME' logs/jpl3h_smoke.log | cut -c1-600; echo SMOKE_OK $(date -u +%H:%M:%S)
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 8 ] || { echo DISQUE_INSUFFISANT; exit 1; }
P=""
for g in 0 1; do python -I scripts/jml_unt_dump_m.py --kind sc --csv $C --outdir $O/lp --gpu $g --parts 2 --workers 3 > logs/jpl3h_dump$g.log 2>&1 & P="$P $!"; done
taskset -c 6-15 python -I scripts/unc_nbest.py --lpdir $O/lp --outdir $O/nb --procs 8 --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --alpha $AL --beta $BE --wait > logs/jpl3h_nbest.log 2>&1 &
NB=$!
for p in $P; do wait $p || { echo DUMP_SC_KO; kill $NB; exit 1; }; done
echo FIN_DUMP_SC $(date -u +%H:%M:%S)
P=""
for g in 0 1; do python -I scripts/jml_unt_dump_m.py --kind xlsr --csv $C --outdir $O/lp_x --gpu $g --parts 2 --workers 3 > logs/jpl3h_xlsr$g.log 2>&1 & P="$P $!"; done
for p in $P; do wait $p || { echo DUMP_XLSR_KO; kill $NB; exit 1; }; done
echo FIN_DUMP_XLSR $(date -u +%H:%M:%S)
wait $NB || { echo NBEST_KO; tail -n 20 logs/jpl3h_nbest.log; exit 1; }
grep FIN_NBEST logs/jpl3h_nbest.log
for c in $CFGS; do IFS=: read N CA CB CW <<< "$c"
  taskset -c 0-13 python3 -I scripts/jml_unt_select.py --nbdir $O/nb --c1bdir $O/lp_x --csv $C --outdir $O/sel_$N --procs 12 --a $CA --b $CB --wc1b $CW --margins 0,1,2,3,4 > logs/jpl3h_select_$N.log 2>&1 || { echo SELECT_KO $N; tail -n 20 logs/jpl3h_select_$N.log; exit 1; }
  python3 -I scripts/pl_compare.py --old diag_jmlpl/sel/labels_m2.csv --oldall diag_jmlpl/sel/sel_all.pkl --new $O/sel_$N --out $O/compare_$N.json > logs/jpl3h_compare_$N.log 2>&1 || { echo COMPARE_KO $N; exit 1; }
  echo FORMULE $N; grep RESUME logs/jpl3h_select_$N.log | cut -c1-2500; grep RESUME logs/jpl3h_compare_$N.log | cut -c1-3000
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
