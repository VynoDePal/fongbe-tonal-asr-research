#!/bin/bash
# Dossier systeme de la combinaison : les deux modeles INT8 et leurs n-grammes comptent dans la taille.
cd /workspace/zindi
rm -rf system_combo && mkdir -p system_combo/char system_combo/syl
cp system_b1u_full/model_int8.pt system_b1u_full/vocab.json system_b1u_full/lm.bin system_b1u_full/unigrams.txt system_combo/char/
cp system_syl3/model_int8.pt system_syl3/vocab.json system_syl3/lm.bin system_syl3/unigrams.txt system_combo/syl/
THR=${1:-0.0}
printf "{"char": {"alpha": 0.8, "beta": 1.0}, "syl": {"alpha": 0.5, "beta": 2.0}, "beam": 32, "thr": %s}" $THR > system_combo/combo.json
cat system_combo/combo.json; echo
du -sb system_combo
