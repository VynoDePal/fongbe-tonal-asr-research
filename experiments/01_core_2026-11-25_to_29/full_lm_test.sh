#!/bin/bash
# Reconstruit le 4-gramme sur FULL (transcriptions fiables + Bible, validation comprise), puis transcrit le test.
set -euo pipefail
cd /workspace/zindi
K=kenlm/build/bin; O=lm
$K/lmplz -o 4 --discount_fallback -S 4G -T $O < $O/FULL.txt > $O/FULL_4.arpa 2>/dev/null
$K/build_binary trie $O/FULL_4.arpa $O/FULL_4.bin > /dev/null 2>&1
rm -f $O/FULL_4.arpa
echo "FULL_4.bin $(stat -c %s $O/FULL_4.bin) octets"
mkdir -p system_b1u_full
cp system_b1u_final/model_int8.pt system_b1u_final/vocab.json system_b1u_full/
cp $O/FULL_4.bin system_b1u_full/lm.bin
cp $O/FULL.unigrams.txt system_b1u_full/unigrams.txt
cp system_b1u_lm/lm.json system_b1u_full/lm.json
cat system_b1u_full/lm.json; echo
echo "taille systeme $(du -sb system_b1u_full | cut -f1) octets"
head -4 val_check.csv > /tmp/v3f.csv
python -I scripts/infer.py --csv /tmp/v3f.csv --root data --output /tmp/v3f_out.csv --weights system_b1u_full 2>/dev/null
echo "essai 3 clips: $(($(wc -l < /tmp/v3f_out.csv)-1)) lignes"
echo ESSAI_OK
bash scripts/run_test.sh system_b1u_full sub_b1u_full 15
echo FIN_TOUT
