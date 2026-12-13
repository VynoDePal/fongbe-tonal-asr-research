#!/bin/bash
cd /workspace/zindi
python -I scripts/check_roundtrip.py || exit 1
du -sb system_combo; cat system_combo/combo.json; echo
head -4 val_check.csv > /tmp/v3c.csv
python -I scripts/infer_combo.py --csv /tmp/v3c.csv --root data --output /tmp/v3c_out.csv --weights system_combo 2>&1 | grep -v -i -e TypedStorage -e device=storage -e Unigrams -e "UNK token" -e "length > 1" | tail -5
cat /tmp/v3c_out.csv || exit 1
echo FIN_ESSAI
taskset -c 15 python -I official/measure_frugality.py --weights system_combo --command "python -I scripts/infer_combo.py --csv {csv} --root {root} --output {output} --weights system_combo" --csv val_check.csv --root data --report logs/frugal_combo.json --allow-network
echo FIN_TOUT
