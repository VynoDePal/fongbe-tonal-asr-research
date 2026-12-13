#!/bin/bash
# Union a3h + FonW2V fwft4 a 50 % de l'audio : reglage FP32 (controle), export INT8 de fwft4, probabilites de validation INT8 sur CPU,
# N-best KenLM AJ_5, reglage du choix sur l'union avec fwft4 INT8 (1000 clips, bootstrap face a a3h + XLS-R), puis inference reelle
# (scripts/infer_union.py) et frugalite officielle sur val_check. Aucune soumission ni checkpoint existant modifie.
set -u
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
R=/workspace/fonw2v/fwu_r1; C=/workspace/fonw2v/code_r10/downstream/asr
O=diag_fwu2; SYS=system_avgsc3h_full; FW=system_fwu_fw4; CK=runs/fwft4/best.pt
LPQ=lm/val_logprobs_fwft4_int8.pkl; NBQ=$O/nb_fwft4_int8.pkl
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in $CK $SYS/model_int8.pt $SYS/lm.json scripts/fw_int8.py scripts/infer_w2v_sc.py scripts/infer_union.py scripts/wnb_prepare.py scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl diag_avgsc/nb_avgsc3h.pkl diag_fwft3/nb_fwft4.pkl lm/val_logprobs_avgsc3h.pkl lm/val_logprobs_fwft4.pkl lm/AJ_5.bin lm/AJ.unigrams.txt val_check.csv official/measure_frugality.py $C/fw_check_int8.py $C/fw_dump_int8.py $R/union_sel2.py; do [ -s $f ] || { echo ABSENT $f; exit 1; }; done
cmp -s $C/fw_int8.py scripts/fw_int8.py || { echo FW_INT8_DIFFERENT; exit 1; }
cmp -s $R/infer_union.py scripts/infer_union.py || { echo INFER_UNION_DIFFERENT; exit 1; }
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 2 ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum $CK $SYS/model_int8.pt diag_avgsc/sel_avgsc3h.pkl diag_avgsc/nb_avgsc3h.pkl diag_fwft3/nb_fwft4.pkl lm/val_logprobs_avgsc3h.pkl lm/val_logprobs_fwft4.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
[ -s $O/union_fp32.json ] || taskset -c 0-13 python -I $R/union_sel2.py diag_fwft3/nb_fwft4.pkl lm/val_logprobs_fwft4.pkl $O/union_fp32.json $O/sel_fp32.json 0.5 0.5623 > logs/fwu2_union_fp32.log 2>&1 || { echo UNION_FP32_KO; tail -n 20 logs/fwu2_union_fp32.log; exit 1; }
grep -E '^(CONTROLE|TAB q 0.5 )' logs/fwu2_union_fp32.log | cut -c1-600
if [ ! -s $FW/model_int8.pt ]; then
  [ -e $FW ] && { echo FW_PARTIEL; exit 1; }
  CUDA_VISIBLE_DEVICES= python -I scripts/fw_int8.py export $CK $FW > logs/fwu2_export.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/fwu2_export.log; exit 1; }
  sha256sum $FW/model_int8.pt > $FW.sha256
fi
grep EXPORT logs/fwu2_export.log
if [ ! -e $O/check_ok ]; then
  CUDA_VISIBLE_DEVICES= python -I $C/fw_check_int8.py $CK $FW 20 > logs/fwu2_check.log 2>&1 || { echo CONTROLE_INT8_KO; tail -n 15 logs/fwu2_check.log; exit 1; }
  touch $O/check_ok
fi
grep CONTROLE_INT8 logs/fwu2_check.log
[ -s $LPQ ] || CUDA_VISIBLE_DEVICES= taskset -c 0-13 python -I $C/fw_dump_int8.py --sysdir $FW --out $LPQ --procs 10 > logs/fwu2_dump.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/fwu2_dump.log; exit 1; }
grep FIN_XINT8 logs/fwu2_dump.log
RTF=$(python3 -I -c "import json;l=[x for x in open('logs/fwu2_dump.log') if x.startswith('FIN_XINT8')][-1];print(json.loads(l.split(' ',1)[1])['rtf_modele_1thread'])") || { echo RTF_ABSENT; exit 1; }
echo RTF_ENCODEUR_FWFT4_INT8 $RTF
[ -s $NBQ ] || taskset -c 0-13 python -I scripts/wnb_prepare.py --pkl $LPQ --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --all --beams 32 --K 16 --procs 14 --out $NBQ > logs/fwu2_nb.log 2>&1 || { echo NB_KO; tail -n 20 logs/fwu2_nb.log; exit 1; }
[ -s $O/union_int8.json ] || taskset -c 0-13 python -I $R/union_sel2.py $NBQ $LPQ $O/union_int8.json $O/sel_int8.json 0.5 $RTF > logs/fwu2_union_int8.log 2>&1 || { echo UNION_INT8_KO; tail -n 20 logs/fwu2_union_int8.log; exit 1; }
grep -E '^(CLIPS|CONTROLE|TAB|ORACLE)' logs/fwu2_union_int8.log | cut -c1-600
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/union_int8_sel.pkl $O/cmp_int8-vs-a3h_xlsr.json > logs/fwu2_cmp.log 2>&1 || { echo CMP_KO; exit 1; }
python3 -I -c "import json;d=json.load(open('$O/cmp_int8-vs-a3h_xlsr.json'));print('CMP_ALIGN',json.dumps(d['best_e']))"
[ -s $FW/sel.json ] || cp $O/sel_int8.json $FW/sel.json
echo SEL $(cat $FW/sel.json)
python3 -I -c "import os;t=sum(os.path.getsize(os.path.join(d,f)) for d in ('$SYS','$FW') for f in os.listdir(d));print('taille_systeme_Mo',round(t/1e6,1))"
head -5 val_check.csv > logs/fwu2_smoke_in.csv
taskset -c 4 python -I scripts/infer_union.py --csv logs/fwu2_smoke_in.csv --root data --output logs/fwu2_smoke_out.csv --weights $SYS --fw $FW --stats logs/fwu2_smoke_stats.json > logs/fwu2_smoke.log 2>&1 || { echo ESSAI_KO; grep -vi warn logs/fwu2_smoke.log | tail -n 20; exit 1; }
[ $(wc -l < logs/fwu2_smoke_out.csv) -eq 5 ] || { echo ESSAI_LIGNES_KO; exit 1; }
echo ESSAI_OK $(cat logs/fwu2_smoke_stats.json)
if [ ! -s logs/frugal_fwu2.json ]; then
  taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $FW --command "python -I scripts/infer_union.py --csv {csv} --root {root} --output {output} --weights $SYS --fw $FW --stats logs/fwu2_frugal_stats.json" --csv val_check.csv --root data --report logs/frugal_fwu2.json --allow-network > logs/frugal_fwu2.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_fwu2.log; exit 1; }
fi
python3 -I - <<'PY'
import json
for n,f in (('a3h+XLS-R','logs/frugal_ja3h.json'),('w2vclean+XLS-R','logs/frugal_wcl.json'),('a3h+FonW2V verif','logs/frugal_fwver.json'),('UNION a3h+fwft4','logs/frugal_fwu2.json')):
    try: v=json.load(open(f))
    except Exception as e: print('FRUGAL',n,'absent'); continue
    print('FRUGAL',n,json.dumps(dict(taille_Mo=round(v['size_bytes']/1e6,1),RTF=v['RTF'],memoire_Go=round(v['peak_memory_bytes']/1e9,2),score_val_check=round(v['score']['score'],5),verdict=v['verdict'])))
PY
echo STATS $(cat logs/fwu2_frugal_stats.json 2>/dev/null)
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
