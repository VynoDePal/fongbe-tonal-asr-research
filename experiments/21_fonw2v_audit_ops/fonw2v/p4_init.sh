#!/bin/bash
R=/workspace/fonw2v/runs
for d in $R/stage1/ckpt_step000050 $R/stage1/ckpt_step000100; do
  if [ -d $d ]; then grep -q "$d" /workspace/zindi/diag_omni/preserve_sha256.txt && { echo PROTEGE $d; exit 1; }; s=$(du -sh $d | cut -f1); rm -rf -- $d; echo SUPPRIME $s $d; else echo ABSENT $d; fi
done
df -h /workspace | tail -1
cd /workspace/zindi
ls -la diag_layers | head; ls scripts | grep -i probe; ls -d diag_probe* 2>/dev/null; for d in diag_probe*; do ls -la $d | head -20; done
