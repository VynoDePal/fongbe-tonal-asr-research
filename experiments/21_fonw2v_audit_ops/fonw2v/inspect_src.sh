#!/bin/bash
# Audit FonW2V : lecture seule du code installe (fairseq2, omnilingual-asr).
PY=/workspace/omni-venv/bin/python
SP=$($PY -I -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
echo SP $SP
ls $SP/omnilingual_asr/models/wav2vec2_ssl
echo =====CONFIG_SSL
for f in $SP/omnilingual_asr/models/wav2vec2_ssl/*.py; do echo "## $f"; head -150 $f; done
echo =====CARDS
ls $SP/omnilingual_asr/cards 2>/dev/null
grep -rn -B2 -A8 'omniASR_W2V_300M' $SP/omnilingual_asr/cards 2>/dev/null | head -40
echo =====FS2_W2V
ls $SP/fairseq2/models/wav2vec2
echo =====RECIPES
find $SP/fairseq2 $SP/omnilingual_asr -ipath '*recipe*' -name '*.py' 2>/dev/null | head -60
find $SP/fairseq2 -iname '*pretrain*' 2>/dev/null | head
