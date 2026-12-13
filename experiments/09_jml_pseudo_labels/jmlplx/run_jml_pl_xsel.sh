#!/bin/bash
# Systeme jml_pl_xsel : w2vpl (runs/w2vpl/best.pt, pseudo-etiquettes JML) INT8 + KenLM FULLJ_5 (alpha 0.5, beta 0.5, faisceau 32),
# verification XLS-R INT8 (system_xlsr_selA, inchange). Essai 4 clips, frugalite officielle, puis transcription du test si conforme.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
SYS=system_w2vpl_full; VER=system_xlsr_selA; OUT=sub_jml_pl_xsel
for d in $SYS $OUT; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
pgrep -f python > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
sha256sum runs/w2vpl/best.pt > logs/w2vpl_best_sha256.txt
sha256sum sub_jml_xsel/submission.csv sub_jml_xsel/plain.csv > logs/jml_xsel_sub_sha256.txt
python -I scripts/export_w2v.py runs/w2vpl/best.pt $SYS lm/FULLJ_5.bin lm/FULLJ.unigrams.txt 0.5 0.5 > logs/export_w2vpl.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/export_w2vpl.log; exit 1; }
grep -E 'pas|couches|total' logs/export_w2vpl.log | cut -c1-300
sha256sum $SYS/model_int8.pt > $SYS.sha256
du -cbL $SYS $VER | tail -n 1 | awk '{printf "taille_systeme %.1f Mo\n", $1/1e6}'
head -5 val_check.csv > logs/jplx_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx.py --csv logs/jplx_smoke_in.csv --root data --output logs/jplx_smoke_out.csv --weights $SYS --kd $VER --stats logs/jplx_smoke_stats.json > logs/jplx_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 20 logs/jplx_smoke.log; exit 1; }
cat logs/jplx_smoke_stats.json; echo; wc -l logs/jplx_smoke_out.csv
echo FIN_SMOKE $(date -u +%H:%M:%S)
taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $VER --command "python -I scripts/infer_selx.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER" --csv val_check.csv --root data --report logs/frugal_jplx.json --allow-network > logs/frugal_jplx.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_jplx.log; exit 1; }
grep -v -i -e TypedStorage -e device=storage logs/frugal_jplx.log | tail -n 6
python3 -I -c "import json,sys;v=json.load(open('logs/frugal_jplx.json'))['verdict'];print('VERDICT',v);sys.exit(0 if all(v[k]=='compliant' for k in ('size','RTF','memory')) else 1)" || { echo NON_CONFORME; exit 1; }
echo FRUGAL_OK $(date -u +%H:%M:%S)
bash scripts/run_test_xsel.sh $SYS $VER $OUT 14 > logs/test_jml_pl_xsel.log 2>&1 || { echo TEST_KO; tail -n 20 logs/test_jml_pl_xsel.log; exit 1; }
cat logs/test_jml_pl_xsel.log
python3 -I -c "import csv;a={r['id']:r['transcription'] for r in csv.DictReader(open('sub_jml_xsel/plain.csv',encoding='utf-8'))};b={r['id']:r['transcription'] for r in csv.DictReader(open('$OUT/plain.csv',encoding='utf-8'))};print('differences_vs_jml_xsel',sum(1 for i in a if a[i]!=b.get(i)),'sur',len(a))"
sha256sum -c logs/w2vpl_best_sha256.txt
sha256sum -c logs/jml_xsel_sub_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
