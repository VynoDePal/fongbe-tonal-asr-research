#!/bin/bash
# Mesure officielle de frugalite du systeme B1U + KenLM A_4 (coeur 15, reseau coupe).
cd /workspace/zindi
ROOT=data; head -2 val_check.csv | tail -1 | grep -q "^[^,]*,data/" && ROOT=.
taskset -c 15 python -I official/measure_frugality.py --weights system_b1u_lm --command "python -I scripts/infer.py --csv {csv} --root {root} --output {output} --weights system_b1u_lm" --csv val_check.csv --root $ROOT --report logs/frugal_lm.json
echo FIN
