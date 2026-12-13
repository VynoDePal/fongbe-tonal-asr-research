#!/bin/bash
# Test T5 : desactiver conformer_conv_dropout (seule source d'alea restante en mode entrainement), lanceur relancable, relance.
set -e
cd /workspace/zindi
[ -e runs/w2vsc ] && { echo RUN_EXISTE; exit 1; }
echo AVANT $(grep -c 'final_dropout=0.0).float()' scripts/test_scctc.py)
sed -i 's/final_dropout=0.0).float()/final_dropout=0.0,conformer_conv_dropout=0.0).float()/' scripts/test_scctc.py
echo APRES $(grep -c 'conformer_conv_dropout=0.0' scripts/test_scctc.py)
sed -i 's#^python3 -I scripts/patch_dump_sc.py#[ -e scripts/dump_val_logprobs_sc.py ] || python3 -I scripts/patch_dump_sc.py#' scripts/run_w2vsc.sh
grep -n patch_dump scripts/run_w2vsc.sh
bash -n scripts/run_w2vsc.sh
setsid nohup bash scripts/run_w2vsc.sh > logs/run_w2vsc.log 2>&1 < /dev/null &
sleep 3; echo LANCE
