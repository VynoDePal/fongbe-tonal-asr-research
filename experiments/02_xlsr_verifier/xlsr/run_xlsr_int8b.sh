#!/bin/bash
# Reprise : log-probabilites CPU INT8 (export deja fait), puis selection et bootstrap.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
for essai in 1 2 3; do
  taskset -c 0-13 python -I scripts/dump_val_xlsr_int8.py --ckpt runs/xlsr_ext/best.pt --sysdir system_xlsr_sel --out lm/val_logprobs_xlsr_ext_int8.pkl --procs 8 --skip-export >> logs/xlsr_int8_dump.log 2>&1 && break
  echo REPRISE_$essai
done
[ -f lm/val_logprobs_xlsr_ext_int8.pkl ] || { echo DUMP_KO; exit 1; }
grep -E 'FIN_XINT8' logs/xlsr_int8_dump.log | tail -n 1
RTF=$(python -I -c "import json;l=[x for x in open('logs/xlsr_int8_dump.log') if x.startswith('FIN_XINT8')][-1];print(json.loads(l.split(' ',1)[1])['rtf_modele_1thread'])")
echo RTF_XLSR=$RTF
taskset -c 0-13 python -I scripts/sel_avg70_v.py --lp lm/val_logprobs_xlsr_ext_int8.pkl --rtf-kd $RTF --out diag_unc/selv_xlsr8.json --dump diag_unc/selv_xlsr8.pkl --procs 12 > logs/selv_xlsr8.log 2>&1 || { echo SEL_KO; exit 1; }
python -I scripts/cmp_ver.py diag_unc/selv_kd.pkl diag_unc/selv_xlsr8.pkl diag_unc/cmp_xlsr8_vs_kd.json > logs/cmp_xlsr8_vs_kd.log 2>&1
python -I scripts/cmp_ver.py diag_unc/selv_xlsr.pkl diag_unc/selv_xlsr8.pkl diag_unc/cmp_xlsr8_vs_bf16.json > logs/cmp_xlsr8_vs_bf16.log 2>&1
sha256sum -c logs/xlsr_ext_best_sha256.txt
echo FIN_TOUT
