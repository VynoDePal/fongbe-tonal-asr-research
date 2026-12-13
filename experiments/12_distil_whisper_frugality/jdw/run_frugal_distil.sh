#!/bin/bash
# Test de frugalite de distil-whisper/distil-large-v3.5 (non affine) avec le script officiel : export INT8, essai sur 3 clips,
# puis measure_frugality.py sur les 40 premiers clips de val_check.csv (un coeur, sans GPU). Aucun entrainement, aucune soumission.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
SRC=model/distil-large-v3.5; SYS=system_distil_int8; O=diag_distil; mkdir -p $O logs
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
grep -q FIN logs/dl_distil.log || { echo TELECHARGEMENT_INCOMPLET; tail -n 3 logs/dl_distil.log; exit 1; }
ls -la $SRC | grep -e safetensors -e config
python3 -I -c "import os,sys;t=sum(os.path.getsize(os.path.join(sys.argv[1],f)) for f in os.listdir(sys.argv[1]) if f.endswith('.safetensors'));print('taille_poids_hf_Mo',round(t/1e6,1))" $SRC
echo DEBUT $(date -u +%H:%M:%S)
[ -e $SYS ] || python -I scripts/export_distil_int8.py $SRC $SYS > logs/distil_export.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/distil_export.log; exit 1; }
grep -E 'parametres|taille_int8|FIN' logs/distil_export.log
du -sb $SYS | cut -f1 | xargs -I{} echo taille_systeme_octets {}
head -n 4 val_check.csv > $O/c3.csv
taskset -c 2 python -I scripts/infer_distil.py --csv $O/c3.csv --root data --output $O/c3_out.csv --weights $SYS > logs/distil_smoke.log 2>&1 || { echo SMOKE_KO; grep -v -i warn logs/distil_smoke.log | tail -n 25; exit 1; }
grep STATS logs/distil_smoke.log; echo SMOKE_OK $(date -u +%H:%M:%S)
taskset -c 2 python -I official/measure_frugality.py --weights $SYS --command "python -I scripts/infer_distil.py --csv {csv} --root {root} --output {output} --weights $SYS --stats $O/stats40.json" --csv val_check.csv --root data --limit 40 --report $O/frugal40.json --allow-network > logs/frugal_distil.log 2>&1 || { echo FRUGAL_KO; tail -n 25 logs/frugal_distil.log; }
grep -v -i warn logs/frugal_distil.log | tail -n 12
cat $O/stats40.json 2>/dev/null; echo
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
