#!/bin/bash
# Systeme jml_avg30_xsel : moyenne a30 (0.3 w2vpl + 0.7 w2vjml_ext, runs/plavg30/best.pt) INT8 + KenLM FULLJ_5 (alpha 0.5, beta 0.5, faisceau 32),
# verification XLS-R INT8 (system_xlsr_selA, inchange). Supprime d'abord plavg50 et plavg70 (demande utilisateur).
# Essai 4 clips, frugalite officielle, puis transcription du test si conforme.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
SYS=system_plavg30_full; VER=system_xlsr_selA; OUT=sub_jml_avg30_xsel
for d in $SYS $OUT; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
pgrep -f python > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
[ -f runs/plavg30/best.pt ] || { echo A30_ABSENT; exit 1; }
for d in runs/plavg50 runs/plavg70; do
  if [ -d $d ]; then grep -q "$d/" diag_omni/preserve_sha256.txt && { echo PROTEGE $d; exit 1; }; rm -rf -- $d; echo SUPPRIME $d; fi
done
df -h /workspace | tail -n 1
sha256sum runs/plavg30/best.pt > logs/plavg30_best_sha256.txt
sha256sum sub_jml_xsel/submission.csv sub_jml_pl_xsel/submission.csv > logs/jml_subs_sha256.txt
python -I scripts/export_w2v.py runs/plavg30/best.pt $SYS lm/FULLJ_5.bin lm/FULLJ.unigrams.txt 0.5 0.5 > logs/export_plavg30.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/export_plavg30.log; exit 1; }
grep -E 'pas|couches|total' logs/export_plavg30.log | cut -c1-300
sha256sum $SYS/model_int8.pt > $SYS.sha256
du -cbL $SYS $VER | tail -n 1 | awk '{printf "taille_systeme %.1f Mo\n", $1/1e6}'
head -5 val_check.csv > logs/ja30_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx.py --csv logs/ja30_smoke_in.csv --root data --output logs/ja30_smoke_out.csv --weights $SYS --kd $VER --stats logs/ja30_smoke_stats.json > logs/ja30_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 20 logs/ja30_smoke.log; exit 1; }
cat logs/ja30_smoke_stats.json; echo; wc -l logs/ja30_smoke_out.csv
echo FIN_SMOKE $(date -u +%H:%M:%S)
taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $VER --command "python -I scripts/infer_selx.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER" --csv val_check.csv --root data --report logs/frugal_ja30.json --allow-network > logs/frugal_ja30.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_ja30.log; exit 1; }
grep -v -i -e TypedStorage -e device=storage logs/frugal_ja30.log | tail -n 6
python3 -I -c "import json,sys;v=json.load(open('logs/frugal_ja30.json'))['verdict'];print('VERDICT',v);sys.exit(0 if all(v[k]=='compliant' for k in ('size','RTF','memory')) else 1)" || { echo NON_CONFORME; exit 1; }
echo FRUGAL_OK $(date -u +%H:%M:%S)
bash scripts/run_test_xsel.sh $SYS $VER $OUT 14 > logs/test_jml_avg30_xsel.log 2>&1 || { echo TEST_KO; tail -n 20 logs/test_jml_avg30_xsel.log; exit 1; }
cat logs/test_jml_avg30_xsel.log
for R in sub_jml_xsel sub_jml_pl_xsel; do python3 -I -c "import csv,sys;a={r['id']:r['transcription'] for r in csv.DictReader(open(sys.argv[1]+'/plain.csv',encoding='utf-8'))};b={r['id']:r['transcription'] for r in csv.DictReader(open(sys.argv[2]+'/plain.csv',encoding='utf-8'))};print('differences_vs',sys.argv[1],sum(1 for i in a if a[i]!=b.get(i)),'sur',len(a))" $R $OUT; done
sha256sum -c logs/plavg30_best_sha256.txt
sha256sum -c logs/jml_subs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT $(date -u +%H:%M:%S)
