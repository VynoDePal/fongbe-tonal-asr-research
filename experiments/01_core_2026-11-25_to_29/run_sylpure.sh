#!/bin/bash
cd /workspace/zindi
free -g | head -2
python -I scripts/build_lm_sylpure.py || exit 1
taskset -c 6-15 python -I scripts/tune_lm_sylpure.py --pkl lm/val_logprobs_syl2.pkl --grid scripts/grid_sylpure.json --procs 10
echo FIN_TOUT
