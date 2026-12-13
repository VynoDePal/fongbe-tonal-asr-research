#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
O=diag_why; mkdir -p $O
P="taskset -c 0-13 python -I scripts/why_nbest.py --procs 14 --outdir $O"
$P --pkl lm/val_logprobs_w2v.pkl --split val --labels --examples --tag val_lm > $O/val_lm.log 2>&1 || echo KO val_lm
$P --pkl lm/val_logprobs_w2v.pkl --split val --prune --labels --tag val_lm_prune > $O/val_lm_prune.log 2>&1 || echo KO val_lm_prune
$P --pkl lm/val_logprobs_w2v.pkl --split val --nolm --labels --tag val_nolm > $O/val_nolm.log 2>&1 || echo KO val_nolm
$P --pkl lm/train_logprobs_w2v.pkl --split train --nolm --tag train_nolm > $O/train_nolm.log 2>&1 || echo KO train_nolm
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK' ; echo SHA_VERIFIE
echo FIN_TOUT
