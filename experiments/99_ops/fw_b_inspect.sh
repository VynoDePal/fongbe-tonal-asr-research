#!/bin/bash
cd /workspace/zindi
sed -n 1,33p scripts/ctc_model.py
echo =====
grep -n -E 'drop|mask' scripts/ctc_model.py | head -40
echo =====
ls -la runs/fwft1 runs/fwft2 | cut -c1-120
df -h /workspace | tail -1
ps -eo args | grep -E '[t]orchrun|[f]w_train_ft|[m]easure_frugality' | head -3
