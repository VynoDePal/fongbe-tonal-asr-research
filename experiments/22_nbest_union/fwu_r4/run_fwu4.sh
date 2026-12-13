#!/bin/bash
# Pistes 1 et 2 hors ligne, base w2vclean (N-best KenLM AJ_5), bootstrap face a union_wcl_fw4 (diag_fwu3/union_sel.pkl).
# Piste 1 : XLS-R INT8 comme second modele de l'union. Piste 2 : moyenne de poids fwft2 + fwft4 (50/50 et 30/70), comparee en FP32
# a un temoin fwft4 FP32, puis INT8 pour la meilleure (choisie sur le reglage). Aucune soumission ni checkpoint existant modifie.
set -u
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
R=/workspace/fonw2v/fwu_r4; C=/workspace/fonw2v/code_r10/downstream/asr
O=diag_fwu4; REF=diag_fwu3/union_sel.pkl
BASE='diag_clean/nb_w2vclean.pkl lm/val_logprobs_w2vclean.pkl diag_clean/sel_w2vclean.pkl'
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in diag_clean/nb_w2vclean.pkl lm/val_logprobs_w2vclean.pkl diag_clean/sel_w2vclean.pkl $REF diag_fwu2/nb_fwft4_int8.pkl lm/val_logprobs_fwft4_int8.pkl diag_fwft3/nb_fwft4.pkl lm/val_logprobs_fwft4.pkl lm/val_logprobs_xlsr_ext_int8.pkl runs/fwft2/best.pt runs/fwft4/best.pt lm/AJ_5.bin lm/AJ.unigrams.txt scripts/wnb_prepare.py scripts/cmp_align.py scripts/greedy_boot.py scripts/fw_int8.py $C/fw_dump_val.py $C/fw_check_int8.py $C/fw_dump_int8.py $R/union_sel4.py $R/fw_avg.py; do [ -s $f ] || { echo ABSENT $f; exit 1; }; done
ps -eo args | grep -E '[t]orchrun|[i]nfer_union|[i]nfer_selx|[m]easure_frugality|[f]w_dump' && { echo PROCESSUS_ACTIF; exit 1; }
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 6 ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum $REF runs/fwft2/best.pt runs/fwft4/best.pt lm/val_logprobs_xlsr_ext_int8.pkl lm/val_logprobs_fwft4_int8.pkl diag_clean/nb_w2vclean.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
union(){ N=$1; NB=$2; LP=$3; RT=$4
  [ -s $O/$N.json ] || taskset -c 0-13 python -I $R/union_sel4.py $BASE $NB $LP $O/$N.json $O/sel_$N.json $RT 0.32 > logs/fwu4_$N.log 2>&1 || { echo UNION_KO $N; grep -vi warn logs/fwu4_$N.log | tail -n 15 | cut -c1-400; return 1; }
  grep -E '^CHOIX' logs/fwu4_$N.log | python3 -I -c "import sys,json;r=json.loads(sys.stdin.read().split(' ',1)[1]);print('CHOIX $N q',r['part_cible'],'cfg',r['config'],'cout',r['cout'],'reg',r['score_reglage']['composite'],'test',r['score_test']['composite'])"; }
cmpto(){ OLD=$1; N=$2; TAG=$3
  python -I scripts/cmp_align.py $OLD $O/${N}_sel.pkl $O/cmp_${N}_vs_$TAG.json > logs/fwu4_cmp_${N}_$TAG.log 2>&1 || { echo CMP_KO $N $TAG; return 1; }
  python3 -I -c "import json;d=json.load(open('$O/cmp_${N}_vs_$TAG.json'))['best_e'];print('CMP $N vs $TAG ancien',d['ancien']['test']['composite'],'nouveau',d['nouveau']['test']['composite'],json.dumps(d['nouveau_vs_ancien']))"; }
echo == PISTE 1 XLS-R
[ -s $O/nb_xlsr.pkl ] || taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_xlsr_ext_int8.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_xlsr.pkl > logs/fwu4_nb_xlsr.log 2>&1 || { echo NB_XLSR_KO; tail -n 10 logs/fwu4_nb_xlsr.log; exit 1; }
union p1_xlsr $O/nb_xlsr.pkl lm/val_logprobs_xlsr_ext_int8.pkl 0.4615 || exit 1
cmpto $REF p1_xlsr union_wcl_fw4
union ref_fw4i8 diag_fwu2/nb_fwft4_int8.pkl lm/val_logprobs_fwft4_int8.pkl 0.563 || exit 1
cmpto $REF ref_fw4i8 union_wcl_fw4
echo == PISTE 2 MOYENNE fwft2 + fwft4
for WA in 50 30; do
  CK=runs/fwavg$WA/best.pt
  [ -s $CK ] || python -I $R/fw_avg.py runs/fwft2/best.pt runs/fwft4/best.pt 0.$WA $CK > logs/fwu4_avg$WA.log 2>&1 || { echo AVG_KO $WA; tail -n 10 logs/fwu4_avg$WA.log; exit 1; }
  [ -s lm/val_logprobs_fwavg$WA.pkl ] || CUDA_VISIBLE_DEVICES=0 python -I $C/fw_dump_val.py $CK lm/val_logprobs_fwavg$WA.pkl > logs/fwu4_dump_avg$WA.log 2>&1 || { echo DUMP_KO $WA; tail -n 10 logs/fwu4_dump_avg$WA.log; exit 1; }
  [ -s $O/nb_avg$WA.pkl ] || taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl lm/val_logprobs_fwavg$WA.pkl --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_avg$WA.pkl > logs/fwu4_nb_avg$WA.log 2>&1 || { echo NB_KO $WA; exit 1; }
done
python3 -I scripts/greedy_boot.py fwft4 fwft4=lm/val_logprobs_fwft4.pkl fwavg50=lm/val_logprobs_fwavg50.pkl fwavg30=lm/val_logprobs_fwavg30.pkl $O/greedy_avg.json > logs/fwu4_greedy.log 2>&1 && grep GLOUTON logs/fwu4_greedy.log | cut -c1-500
union ctl_fw4fp diag_fwft3/nb_fwft4.pkl lm/val_logprobs_fwft4.pkl 0.563 || exit 1
for WA in 50 30; do union avg${WA}fp $O/nb_avg$WA.pkl lm/val_logprobs_fwavg$WA.pkl 0.563 || exit 1; cmpto $O/ctl_fw4fp_sel.pkl avg${WA}fp ctl_fw4fp; done
BEST=$(python3 -I - <<'PY'
import json
s={n:json.load(open('diag_fwu4/%s.json'%n))['choix_sur_reglage']['score_reglage']['composite'] for n in ('ctl_fw4fp','avg50fp','avg30fp')}
print(min(('avg50fp','avg30fp'),key=lambda n:s[n]), s['ctl_fw4fp'], s['avg50fp'], s['avg30fp'])
PY
)
echo CHOIX_MOYENNE_REGLAGE $BEST
WA=$(echo $BEST | cut -d' ' -f1 | tr -dc 0-9)
SV=system_fwavg$WA; LPQ=lm/val_logprobs_fwavg${WA}_int8.pkl
if [ ! -s $SV/model_int8.pt ]; then
  [ -e $SV ] && { echo SV_PARTIEL; exit 1; }
  CUDA_VISIBLE_DEVICES= python -I scripts/fw_int8.py export runs/fwavg$WA/best.pt $SV > logs/fwu4_export.log 2>&1 || { echo EXPORT_KO; tail -n 10 logs/fwu4_export.log; exit 1; }
  sha256sum $SV/model_int8.pt > $SV.sha256
fi
CUDA_VISIBLE_DEVICES= python -I $C/fw_check_int8.py runs/fwavg$WA/best.pt $SV 20 > logs/fwu4_check.log 2>&1 || { echo CONTROLE_INT8_KO; tail -n 10 logs/fwu4_check.log; exit 1; }
grep CONTROLE_INT8 logs/fwu4_check.log
[ -s $LPQ ] || CUDA_VISIBLE_DEVICES= taskset -c 0-13 python -I $C/fw_dump_int8.py --sysdir $SV --out $LPQ --procs 10 > logs/fwu4_dump_int8.log 2>&1 || { echo DUMP_INT8_KO; tail -n 10 logs/fwu4_dump_int8.log; exit 1; }
grep FIN_XINT8 logs/fwu4_dump_int8.log
RT=$(python3 -I -c "import json;l=[x for x in open('logs/fwu4_dump_int8.log') if x.startswith('FIN_XINT8')][-1];print(json.loads(l.split(' ',1)[1])['rtf_modele_1thread'])")
[ -s $O/nb_avg${WA}_int8.pkl ] || taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl $LPQ --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $O/nb_avg${WA}_int8.pkl > logs/fwu4_nb_int8.log 2>&1 || { echo NB_INT8_KO; exit 1; }
union p2_avg${WA}i8 $O/nb_avg${WA}_int8.pkl $LPQ $RT || exit 1
cmpto $REF p2_avg${WA}i8 union_wcl_fw4
cmpto $O/ref_fw4i8_sel.pkl p2_avg${WA}i8 ref_fw4i8
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
