#!/bin/bash
cd /workspace/zindi
cat scripts/xlsr_int8.py
echo =====
cat scripts/infer_selx_sc.py
echo =====
sed -n 1,60p scripts/sel_avg70_v.py
echo =====
ls -la system_xlsr_selA3H system_xlsr_selCL; cat system_xlsr_selA3H/sel.json; echo; cat system_xlsr_selA3H/config.json | head -c 600; echo
python3 -I -c "import json;a=json.load(open('scripts/vocab_b1.json'))['symbols'];b=json.load(open('system_avgsc3h_full/vocab.json'));c=json.load(open('system_xlsr_selA/vocab.json'));print('VOCAB_EGAUX',a==b,b==c,len(a))"
ls -t logs | grep -i -E 'a3h_xsel|avg3h' | head; ls sub_jml_avg3h_xsel
grep -n -E 'measure_frugality|frugal' scripts/run_jml_avg3h_xsel.sh | head -10
free -g | head -2
