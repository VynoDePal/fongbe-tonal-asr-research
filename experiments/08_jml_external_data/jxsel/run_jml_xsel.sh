#!/bin/bash
# Systeme jml_xsel : w2vjml prolonge (runs/w2vjml_ext/best.pt) INT8 + KenLM FULLJ_5 (alpha 0.5, beta 0.5, faisceau 32),
# verification XLS-R INT8 (system_xlsr_selA). Essai 4 clips, mesure officielle de frugalite (coeur seul),
# puis transcription du test seulement si les trois limites sont respectees.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
SYS=system_w2vjml_full; VER=system_xlsr_selA; OUT=sub_jml_xsel
for d in $SYS $OUT; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
pgrep -f python > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
sha256sum runs/w2vjml_ext/best.pt > logs/w2vjml_ext_best_sha256.txt
python -I scripts/export_w2v.py runs/w2vjml_ext/best.pt $SYS lm/FULLJ_5.bin lm/FULLJ.unigrams.txt 0.5 0.5 > logs/export_w2vjml.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/export_w2vjml.log; exit 1; }
grep -E 'pas|couches|total' logs/export_w2vjml.log | cut -c1-300
sha256sum $SYS/model_int8.pt > $SYS.sha256
du -cbL $SYS $VER | tail -n 1 | awk '{printf "taille_systeme %.1f Mo\n", $1/1e6}'
head -5 val_check.csv > logs/jxsel_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx.py --csv logs/jxsel_smoke_in.csv --root data --output logs/jxsel_smoke_out.csv --weights $SYS --kd $VER --stats logs/jxsel_smoke_stats.json > logs/jxsel_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 20 logs/jxsel_smoke.log; exit 1; }
cat logs/jxsel_smoke_stats.json; echo; wc -l logs/jxsel_smoke_out.csv
echo FIN_SMOKE
taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $VER --command "python -I scripts/infer_selx.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER" --csv val_check.csv --root data --report logs/frugal_jxsel.json --allow-network > logs/frugal_jxsel.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_jxsel.log; exit 1; }
grep -v -i -e TypedStorage -e device=storage logs/frugal_jxsel.log | tail -n 6
python3 -I -c "import json,sys;v=json.load(open('logs/frugal_jxsel.json'))['verdict'];print('VERDICT',v);sys.exit(0 if all(v[k]=='compliant' for k in ('size','RTF','memory')) else 1)" || { echo NON_CONFORME; exit 1; }
echo FRUGAL_OK
bash scripts/run_test_xsel.sh $SYS $VER $OUT 14 > logs/test_jml_xsel.log 2>&1 || { echo TEST_KO; tail -n 20 logs/test_jml_xsel.log; exit 1; }
cat logs/test_jml_xsel.log
sha256sum -c logs/w2vjml_ext_best_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
