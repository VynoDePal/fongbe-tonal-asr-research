#!/bin/bash
# Essai : FonW2V affine (runs/fwft2/best.pt) INT8 comme verificateur a la place de XLS-R dans a3h (system_avgsc3h_full).
# Meme N-best a3h (KenLM AJ_5, faisceau 32 -> 16), meme script de selection (reglage sur 1000 clips), bootstrap apparie face a
# a3h + XLS-R (diag_avgsc/sel_avgsc3h.pkl), puis frugalite officielle sur val_check. Aucune soumission ni checkpoint modifie.
set -u
C=/workspace/fonw2v/code_r10
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
O=diag_fwver; VER=system_fwver_sel; SYS=system_avgsc3h_full; CK=runs/fwft2/best.pt; LPQ=lm/val_logprobs_fwft2_int8.pkl
A=$C/downstream/asr
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in sel_avg70_v.py cmp_align.py greedy_boot.py infer_selx_sc.py omni_sc.py ctc_model.py infer_w2v_sc.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s $CK ] && [ -s diag_avgsc/nb_avgsc3h.pkl ] && [ -s diag_avgsc/sel_avgsc3h.pkl ] && [ -s $SYS/model_int8.pt ] && [ -s lm/val_logprobs_fwft2.pkl ] && [ -s lm/val_logprobs_avgsc3h.pkl ] && [ -s lm/val_logprobs_xlsr_ext_int8.pkl ] && [ -s val_check.csv ] && [ -s official/measure_frugality.py ] || { echo ENTREES_ABSENTES; exit 1; }
ps -eo args | grep -E '^(python|python3) -I|torchrun' | grep -v grep > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 3 ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum $CK diag_avgsc/nb_avgsc3h.pkl diag_avgsc/sel_avgsc3h.pkl $SYS/model_int8.pt lm/val_logprobs_avgsc3h.pkl lm/val_logprobs_xlsr_ext_int8.pkl > $O/inputs_sha256.txt
echo REGLAGE_SELECTION_A3H; grep -h 'sel_avg70_v' scripts/run_avgsc*.sh | cut -c1-260
echo DEBUT $(date -u +%H:%M:%S)
[ -f scripts/fw_int8.py ] || cp $A/fw_int8.py scripts/fw_int8.py
cmp -s $A/fw_int8.py scripts/fw_int8.py || { echo FW_INT8_DIFFERENT; exit 1; }
[ -f scripts/infer_selx_fw.py ] || sed 's/^import xlsr_int8 as X$/import fw_int8 as X  # verificateur FonW2V INT8 (seule difference avec infer_selx_sc.py)/' scripts/infer_selx_sc.py > scripts/infer_selx_fw.py
[ $(diff scripts/infer_selx_sc.py scripts/infer_selx_fw.py | grep -c '^[<>]') -eq 2 ] && grep -q '^import fw_int8 as X' scripts/infer_selx_fw.py || { echo COPIE_INFER_SUSPECTE; exit 1; }
if [ ! -s $VER/model_int8.pt ]; then
  [ -e $VER ] && { echo VER_PARTIEL; exit 1; }
  CUDA_VISIBLE_DEVICES= python -I $A/fw_int8.py export $CK $VER > logs/fwver_export.log 2>&1 || { echo EXPORT_KO; tail -n 20 logs/fwver_export.log; exit 1; }
  sha256sum $VER/model_int8.pt > $VER.sha256
fi
grep EXPORT logs/fwver_export.log
if [ ! -e $O/check_ok ]; then
  CUDA_VISIBLE_DEVICES= python -I $A/fw_check_int8.py $CK $VER 20 > logs/fwver_check.log 2>&1 || { echo CONTROLE_INT8_KO; grep -vi warn logs/fwver_check.log | tail -n 15; exit 1; }
  touch $O/check_ok
fi
grep CONTROLE_INT8 logs/fwver_check.log
[ -s $LPQ ] || CUDA_VISIBLE_DEVICES= taskset -c 0-13 python -I $A/fw_dump_int8.py --sysdir $VER --out $LPQ --procs 10 > logs/fwver_dump.log 2>&1 || { echo DUMP_KO; tail -n 20 logs/fwver_dump.log; exit 1; }
grep FIN_XINT8 logs/fwver_dump.log
RTF=$(python3 -I -c "import json;l=[x for x in open('logs/fwver_dump.log') if x.startswith('FIN_XINT8')][-1];print(json.loads(l.split(' ',1)[1])['rtf_modele_1thread'])") || { echo RTF_ABSENT; exit 1; }
echo RTF_VERIFICATEUR $RTF
python3 -I scripts/greedy_boot.py a3h a3h=lm/val_logprobs_avgsc3h.pkl xlsr_int8=lm/val_logprobs_xlsr_ext_int8.pkl fwft2_fp32=lm/val_logprobs_fwft2.pkl fwft2_int8=$LPQ $O/greedy.json > logs/fwver_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/fwver_greedy.log; exit 1; }
grep GLOUTON logs/fwver_greedy.log | cut -c1-700
[ -s $O/sel_fwver.pkl ] || taskset -c 0-13 python -I scripts/sel_avg70_v.py --nb diag_avgsc/nb_avgsc3h.pkl --lp $LPQ --rtf-kd $RTF --out $O/sel_fwver.json --dump $O/sel_fwver.pkl --procs 12 > logs/fwver_sel.log 2>&1 || { echo SEL_KO; tail -n 20 logs/fwver_sel.log; exit 1; }
echo CHOIX; grep CHOIX logs/fwver_sel.log | head -n 1 | cut -c1-1500
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_fwver.pkl $O/cmp_fwver-vs-a3h_xlsr.json > logs/fwver_cmp.log 2>&1 || { echo CMP_KO; tail -n 20 logs/fwver_cmp.log; exit 1; }
echo CMP fwver vs a3h_xlsr; grep RESUME logs/fwver_cmp.log | cut -c1-3000
if [ ! -s $VER/sel.json ]; then
python3 -I - <<'PY' || { echo SELJSON_KO; exit 1; }
import json
c=json.load(open('diag_fwver/sel_fwver.json'))['avg70']['choix_sur_reglage'];g=c['config']
s=dict(margin_max=c['marge_max'],lam=g['lam'],K=16)
s.update(dict(mode='beam',a=0.0,b=0.0) if 'beam' in g else dict(a=g['a'],b=g['b']))
json.dump(s,open('system_fwver_sel/sel.json','w')); print('SEL',s)
PY
fi
cat $VER/sel.json; echo
du -cbL $SYS $VER | tail -n 1 | awk '{printf "taille_systeme %.1f Mo
", $1/1e6}'
head -5 val_check.csv > logs/fwver_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx_fw.py --csv logs/fwver_smoke_in.csv --root data --output logs/fwver_smoke_out.csv --weights $SYS --kd $VER --stats logs/fwver_smoke_stats.json > logs/fwver_smoke.log 2>&1 || { echo ESSAI_KO; grep -vi warn logs/fwver_smoke.log | tail -n 20; exit 1; }
[ $(wc -l < logs/fwver_smoke_out.csv) -eq 5 ] || { echo ESSAI_LIGNES_KO; exit 1; }
echo ESSAI_OK $(cat logs/fwver_smoke_stats.json)
if [ ! -s logs/frugal_fwver.json ]; then
  taskset -c 2 python -I official/measure_frugality.py --weights $SYS --weights $VER --command "python -I scripts/infer_selx_fw.py --csv {csv} --root {root} --output {output} --weights $SYS --kd $VER" --csv val_check.csv --root data --report logs/frugal_fwver.json --allow-network > logs/frugal_fwver.log 2>&1 || { echo FRUGAL_KO; tail -n 20 logs/frugal_fwver.log; exit 1; }
fi
python3 -I - <<'PY'
import json
for n,f in (('a3h+XLS-R','logs/frugal_ja3h.json'),('a3h+FonW2V','logs/frugal_fwver.json')):
    try: v=json.load(open(f))
    except Exception as e: print('FRUGAL',n,'absent',e); continue
    print('FRUGAL',n,json.dumps(dict(taille_Mo=round(v['size_bytes']/1e6,1),RTF=v['RTF'],memoire_Go=round(v['peak_memory_bytes']/1e9,2),score_val_check=round(v['score']['score'],5),verdict=v['verdict'])))
PY
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
