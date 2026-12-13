#!/bin/bash
# Etape 1 SenseVoiceSmall : frugalite officielle avant tout entrainement. Chargeur autonome (sans FunASR), tete 36 non entrainee,
# INT8 dynamique. Quatre mesures en parallele sur des coeurs physiques distincts, memes conditions :
# sv_seul ; a3h_ref (jml_avg3h_xsel actuel, temoin) ; a3h_sv_remplace (SenseVoice a la place de XLS-R sur les tranches ambigues) ;
# a3h_xlsr_sv (XLS-R inchange + SenseVoice sur tout l audio, pire cas). Aucune soumission ni aucun systeme existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_svfrug; SVD=system_sv_int8; SYS=system_avgsc3h_full; VER=system_xlsr_selA3H
for d in $O $SVD scripts/sv_enc.py; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
ps aux | grep -E '[t]rain_|[m]easure_frugality|[i]nfer_sel' && { echo PROCESSUS_ACTIF; exit 1; }
for f in build_sv_enc.py sv_int8.py sv_check_export.py infer_sv_alone.py infer_selx_sv.py infer_selx_sc.py infer_w2v_sc.py xlsr_int8.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s model/SenseVoiceSmall/model.pt ] && [ -s $SYS/model_int8.pt ] && [ -s $VER/sel.json ] && [ -s val_check.csv ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O logs
sha256sum $SYS/model_int8.pt $VER/model_int8.pt $VER/sel.json model/SenseVoiceSmall/model.pt > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
python3 -I scripts/build_sv_enc.py || { echo BUILD_KO; exit 1; }
CUDA_VISIBLE_DEVICES= python -I scripts/sv_check_export.py model/SenseVoiceSmall $SYS/vocab.json $SVD > logs/sv_export.log 2>&1 || { echo EXPORT_KO; grep -v -i warn logs/sv_export.log | tail -n 30; exit 1; }
grep -E '^(CLES|SPM|EXEMPLE|FP32|INT8|ACCORD|EXPORT|RECHARGE)' logs/sv_export.log | cut -c1-400
head -n 6 val_check.csv > $O/smoke.csv
C1="python -I scripts/infer_sv_alone.py --csv {csv} --root {root} --output {output} --weights $SVD"
C2="python -I scripts/infer_selx_sc.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER"
C3="python -I scripts/infer_selx_sv.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER --sv $SVD --mode replace"
C4="python -I scripts/infer_selx_sv.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER --sv $SVD --mode add"
smoke() { c=$(echo "$2" | sed -e "s#{csv}#$O/smoke.csv#" -e "s#{root}#data#" -e "s#{output}#$O/smoke_$1.csv#"); taskset -c 4 bash -c "$c $3" > logs/sv_smoke_$1.log 2>&1 || { echo SMOKE_KO $1; grep -v -i warn logs/sv_smoke_$1.log | tail -n 20; exit 1; }; echo SMOKE_OK $1 $(($(wc -l < $O/smoke_$1.csv)-1)) lignes; }
smoke sv_seul "$C1" "" || exit 1
smoke a3h_ref "$C2" "" || exit 1
smoke a3h_sv_remplace "$C3" "--stats $O/smoke_remplace_stats.json" || exit 1
smoke a3h_xlsr_sv "$C4" "--stats $O/smoke_add_stats.json" || exit 1
cat $O/smoke_remplace_stats.json; echo; cat $O/smoke_add_stats.json; echo
cmp -s $O/smoke_a3h_ref.csv $O/smoke_a3h_xlsr_sv.csv && echo SORTIE_ADD_IDENTIQUE_REF || echo SORTIE_ADD_DIFFERENTE
echo FIN_SMOKE $(date -u +%H:%M:%S)
mf() { taskset -c $1 python -I official/measure_frugality.py $2 --command "$3" --csv val_check.csv --root data --report $O/frugal_$4.json --allow-network > logs/frugal_sv_$4.log 2>&1; echo CODE_$4 $?; }
mf 2 "--weights $SVD" "$C1" sv_seul &
mf 4 "--weights $SYS --weights $VER" "$C2" a3h_ref &
mf 6 "--weights $SYS --weights $SVD" "$C3" a3h_sv_remplace &
mf 8 "--weights $SYS --weights $VER --weights $SVD" "$C4" a3h_xlsr_sv &
wait
for v in sv_seul a3h_ref a3h_sv_remplace a3h_xlsr_sv; do
  python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print('MESURE',sys.argv[2],json.dumps(dict(taille_Mo=round(d['size_bytes']/1e6,1),detail={k:round(v/1e6,1) for k,v in d['size_detail'].items()},RTF=d['RTF'],memoire_Go=round(d['peak_memory_bytes']/1e9,3),temps_s=d['time_s'],verdict=d['verdict'],score=d.get('score'),retour=d['return_code'])))" $O/frugal_$v.json $v || { echo RAPPORT_ABSENT $v; grep -v -i warn logs/frugal_sv_$v.log | tail -n 15; }
done
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
