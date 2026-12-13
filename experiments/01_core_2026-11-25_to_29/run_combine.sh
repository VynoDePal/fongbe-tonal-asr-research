#!/bin/bash
cd /workspace/zindi
free -g | head -2
taskset -c 0-13 python -I scripts/decode_sys.py --kind char --pkl lm/val_logprobs.pkl --lm lm/A_4.bin --uni lm/A.unigrams.txt --alpha 0.8 --beta 1.0 --out logs/val_char_beams.jsonl || exit 1
taskset -c 0-13 python -I scripts/decode_sys.py --kind syl --pkl lm/val_logprobs_syl3.pkl --lm lm/SYP_4.bin --uni lm/SYP.unigrams.txt --alpha 0.5 --beta 2.0 --out logs/val_syl_beams.jsonl || exit 1
python -I scripts/combine_eval.py logs/val_char_beams.jsonl logs/val_syl_beams.jsonl
echo FIN_TOUT
