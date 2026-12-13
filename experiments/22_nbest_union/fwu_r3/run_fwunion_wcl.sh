#!/bin/bash
# Union w2vclean + FonW2V fwft4 a 50 % de l'audio : N-best w2vclean (KenLM AJ_5) + N-best fwft4 INT8, reglage sur les 1000 clips,
# bootstrap face a union_fw4 et a w2vclean_xsel, systeme system_w2vclean_full (KenLM FULLJ_5) + system_fwu_wcl (fwft4 INT8 en liens
# physiques, sel.json propre), essai 5 clips, frugalite officielle, puis transcription du test (sub_union_wcl_fw4) si conforme.
set -u
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
R=/workspace/fonw2v/fwu_r3
O=diag_fwu3; SYS=system_w2vclean_full; FW0=system_fwu_fw4; FW=system_fwu_wcl; OUT=sub_union_wcl_fw4
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in diag_clean/nb_w2vclean.pkl lm/val_logprobs_w2vclean.pkl diag_clean/sel_w2vclean.pkl diag_fwu2/nb_fwft4_int8.pkl lm/val_logprobs_fwft4_int8.pkl diag_fwu2/union_int8_sel.pkl $SYS/model_int8.pt $SYS/lm.bin $SYS/lm.json $FW0/model_int8.pt $FW0/config.json $FW0/vocab.json scripts/infer_union.py scripts/fw_int8.py scripts/cmp_align.py val_check.csv official/measure_frugality.py $R/union_sel3.py $R/run_test_union2.sh; do [ -s $f ] || { echo ABSENT $f; exit 1; }; done
ps -eo args | grep -E '[t]orchrun|[i]nfer_union|[i]nfer_selx|[m]easure_frugality' && { echo PROCESSUS_ACTIF; exit 1; }
[ "$(sha256sum $SYS/lm.bin | cut -c1-64)" = "$(sha256sum lm/FULLJ_5.bin | cut -c1-64)" ] || { echo LM_PAS_FULLJ; exit 1; }
sha256sum -c $FW0.sha256 || { echo SHA_FW_KO; exit 1; }
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 4 ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum diag_clean/nb_w2vclean.pkl lm/val_logprobs_w2vclean.pkl diag_clean/sel_w2vclean.pkl diag_fwu2/nb_fwft4_int8.pkl lm/val_logprobs_fwft4_int8.pkl diag_fwu2/union_int8_sel.pkl $SYS/model_int8.pt $FW0/model_int8.pt > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
[ -s $O/union.json ] || taskset -c 0-13 python -I $R/union_sel3.py diag_clean/nb_w2vclean.pkl lm/val_logprobs_w2vclean.pkl diag_clean/sel_w2vclean.pkl diag_fwu2/nb_fwft4_int8.pkl lm/val_logprobs_fwft4_int8.pkl $O/union.json $O/sel.json 0.5 0.563 > logs/fwu3_union.log 2>&1 || { echo UNION_KO; grep -vi warn logs/fwu3_union.log | tail -n 20 | cut -c1-500; exit 1; }
grep -E '^(CLIPS|CONTROLE|TAB|ORACLE)' logs/fwu3_union.log | cut -c1-700
python -I scripts/cmp_align.py diag_fwu2/union_int8_sel.pkl $O/union_sel.pkl $O/cmp_vs_union_fw4.json > logs/fwu3_cmp1.log 2>&1 || { echo CMP1_KO; tail -n 10 logs/fwu3_cmp1.log; exit 1; }
python -I scripts/cmp_align.py diag_clean/sel_w2vclean.pkl $O/union_sel.pkl $O/cmp_vs_w2vclean_xsel.json > logs/fwu3_cmp2.log 2>&1 || { echo CMP2_KO; tail -n 10 logs/fwu3_cmp2.log; exit 1; }
python3 -I - <<'PY'
import json
for n,f in (('union_fw4','diag_fwu3/cmp_vs_union_fw4.json'),('w2vclean_xsel','diag_fwu3/cmp_vs_w2vclean_xsel.json')):
    d=json.load(open(f))['best_e']
    print('CMP_VS',n,'ancien_test',json.dumps(d['ancien']['test']),'nouveau_test',json.dumps(d['nouveau']['test']),'bootstrap',json.dumps(d['nouveau_vs_ancien']))
PY
if [ ! -s $FW/model_int8.pt ]; then
  [ -e $FW ] && { echo FW_PARTIEL; exit 1; }
  mkdir $FW && for f in config.json model_int8.pt vocab.json; do ln $FW0/$f $FW/$f; done
  cp $O/sel.json $FW/sel.json
fi
echo SEL $(cat $FW/sel.json)
python3 -I -c "import os;t=sum(os.path.getsize(os.path.join(d,f)) for d in ('$SYS','$FW') for f in os.listdir(d));print('taille_systeme_Mo',round(t/1e6,1))"
head -5 val_check.csv > logs/fwu3_smoke_in.csv
taskset -c 4 python -I scripts/infer_union.py --csv logs/fwu3_smoke_in.csv --root data --output logs/fwu3_smoke_out.csv --weights $SYS --fw $FW --stats logs/fwu3_smoke_stats.json > logs/fwu3_smoke.log 2>&1 || { echo ESSAI_KO; grep -vi warn logs/fwu3_smoke.log | tail -n 20; exit 1; }
[ $(wc -l < logs/fwu3_smoke_out.csv) -eq 5 ] || { echo ESSAI_LIGNES_KO; exit 1; }
echo ESSAI_OK $(cat logs/fwu3_smoke_stats.json)
echo DEBUT_FRUGAL $(date -u +%H:%M:%S)
if [ ! -s logs/frugal_fwu3.json ]; then
  taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $FW --command "python -I scripts/infer_union.py --csv {csv} --root {root} --output {output} --weights $SYS --fw $FW --stats logs/fwu3_frugal_stats.json" --csv val_check.csv --root data --report logs/frugal_fwu3.json --allow-network > logs/frugal_fwu3.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_fwu3.log; exit 1; }
fi
python3 -I - <<'PY'
import json
for n,f in (('w2vclean+XLS-R','logs/frugal_wcl.json'),('UNION a3h+fwft4','logs/frugal_fwu2.json'),('UNION w2vclean+fwft4','logs/frugal_fwu3.json')):
    try: v=json.load(open(f))
    except Exception as e: print('FRUGAL',n,'absent'); continue
    print('FRUGAL',n,json.dumps(dict(taille_Mo=round(v['size_bytes']/1e6,1),RTF=v['RTF'],memoire_Go=round(v['peak_memory_bytes']/1e9,2),score_val_check=round(v['score']['score'],5),verdict=v['verdict'])))
PY
echo STATS_FRUGAL $(cat logs/fwu3_frugal_stats.json 2>/dev/null)
python3 -I -c "import json,sys;v=json.load(open('logs/frugal_fwu3.json'))['verdict'];print('VERDICT',v);sys.exit(0 if all(v[k]=='compliant' for k in ('size','RTF','memory')) else 1)" || { echo NON_CONFORME; exit 1; }
bash $R/run_test_union2.sh $SYS $FW $OUT 14 > logs/test_union_wcl_fw4.log 2>&1 || { echo TEST_KO; tail -n 20 logs/test_union_wcl_fw4.log; exit 1; }
cat logs/test_union_wcl_fw4.log
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
