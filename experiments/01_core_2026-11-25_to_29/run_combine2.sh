#!/bin/bash
cd /workspace/zindi
taskset -c 0-13 python -I scripts/decode_sys.py --kind char --pkl lm/val_logprobs.pkl --lm lm/A_4.bin --uni lm/A.unigrams.txt --alpha 0.8 --beta 1.0 --out logs/val_char_beams2.jsonl || exit 1
taskset -c 0-13 python -I scripts/decode_sys.py --kind syl --pkl lm/val_logprobs_syl3.pkl --lm lm/SYP_4.bin --uni lm/SYP.unigrams.txt --alpha 0.5 --beta 2.0 --out logs/val_syl_beams2.jsonl || exit 1
python -I scripts/combine_eval.py logs/val_char_beams2.jsonl logs/val_syl_beams2.jsonl
echo FIN_COMB2
bash scripts/build_combo.sh 0.0 || exit 1
head -4 val_check.csv > /tmp/v3c.csv
python -I scripts/infer_combo.py --csv /tmp/v3c.csv --root data --output /tmp/v3c_out.csv --weights system_combo 2>&1 | grep -v -i -e warning -e TypedStorage -e device=storage -e Unigrams -e "UNK token" -e "length > 1" | tail -5
cat /tmp/v3c_out.csv || exit 1
echo FIN_ESSAI
taskset -c 15 python -I official/measure_frugality.py --weights system_combo --command "python -I scripts/infer_combo.py --csv {csv} --root {root} --output {output} --weights system_combo" --csv val_check.csv --root data --report logs/frugal_combo.json --allow-network
echo FIN_TOUT
