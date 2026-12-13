#!/bin/bash
# Systeme de soumission : caracteres + 4-gramme FULL, syllabique + n-gramme syllabes FULL.
set -euo pipefail
cd /workspace/zindi
python -I scripts/build_lm_sylpure_full.py
rm -rf system_combo_full && mkdir -p system_combo_full/char system_combo_full/syl
cp system_b1u_full/model_int8.pt system_b1u_full/vocab.json system_b1u_full/lm.bin system_b1u_full/unigrams.txt system_combo_full/char/
cp system_syl3/model_int8.pt system_syl3/vocab.json system_combo_full/syl/
cp lm/SYPF_4.bin system_combo_full/syl/lm.bin
cp lm/SYPF.unigrams.txt system_combo_full/syl/unigrams.txt
cp system_combo/combo.json system_combo_full/combo.json
cat system_combo_full/combo.json; echo
du -sb system_combo_full
head -4 val_check.csv > /tmp/v3cf.csv
python -I scripts/infer_combo.py --csv /tmp/v3cf.csv --root data --output /tmp/v3cf_out.csv --weights system_combo_full 2>/dev/null
cat /tmp/v3cf_out.csv
echo ESSAI_OK
bash scripts/run_test_combo.sh system_combo_full sub_combo_full 15
echo FIN_TOUT
