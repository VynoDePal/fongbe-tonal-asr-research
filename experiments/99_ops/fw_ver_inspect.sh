#!/bin/bash
cd /workspace/zindi
ls system_xlsr_selA system_avgsc3h_full 2>&1 | head; ls -d system_* | head -40
echo =====
ls diag_avgsc | head -30
echo =====
cat scripts/dump_val_xlsr_int8.py | head -60
echo =====
grep -n -E 'xlsr|ver|int8|quant|argparse|add_argument|def |load' scripts/infer_selx_sc.py | head -80
echo =====
wc -l scripts/infer_selx_sc.py scripts/sel_avg70_v.py
ls scripts | grep -i -E 'xlsr|export|frugal|quant' | head -30
echo =====
ls -t logs | grep -i -E 'frugal|a3h|avg3h' | head -10
cat logs/frugal_wcl.json 2>/dev/null | head -c 1500
echo
df -h /workspace | tail -1
