#!/bin/bash
cd /workspace/zindi
taskset -c 14-15 python -I scripts/export_system.py runs/syl3/best.pt system_syl3 || exit 1
cp lm/SYP_4.bin system_syl3/lm.bin && cp lm/SYP.unigrams.txt system_syl3/unigrams.txt
du -sb system_syl3 system_b1u_full
echo FIN_EXPORT
