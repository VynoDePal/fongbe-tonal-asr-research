#!/bin/bash
set -u
export PYTHONDONTWRITEBYTECODE=1
H=/workspace/hfpub; R=/workspace/fonw2v/hfpub_r2
cd /workspace/zindi || exit 1
for d in fongbe-tonal-asr-union fongbe-w2v-bert-2.0-sc-ctc fonw2v-300m; do [ -d $H/$d ] || { echo ABSENT $d; exit 1; }; done
cp $R/cards/union.md $H/fongbe-tonal-asr-union/README.md
cp $R/cards/wbert.md $H/fongbe-w2v-bert-2.0-sc-ctc/README.md
cp $R/cards/fonw2v.md $H/fonw2v-300m/README.md
grep -qF "'\\t'" $H/fongbe-tonal-asr-union/transcribe.py && python3 -I $R/fix_tab.py
echo == TESTS $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES= python3 -I $R/test_snippets.py 2>&1 | grep -E '^TEST' || { echo TESTS_KO; exit 1; }
(cd $H/fongbe-tonal-asr-union && python3 -I transcribe.py /path/to/audio.wav 2>/dev/null) | cat -A | cut -c1-200
find $H -name __pycache__ -prune -exec rm -rf {} \;
echo == ENVOI $(date -u +%H:%M:%S)
python3 -I $R/upload.py 2>&1 | grep -v -i -e warn -e token || { echo UPLOAD_KO; exit 1; }
echo FIN_TOUT $(date -u +%H:%M:%S)
