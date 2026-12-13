#!/bin/bash
cd /workspace/zindi
awk '/^DEBUT_TEST/{f=1} f' logs/test_union_wcl_fw4.log 2>/dev/null | cut -c1-600
echo =====
tail -n 12 logs/run_fwunion_wcl.log | cut -c1-400
echo =====
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
echo SORTIES $(ls sub_union_wcl_fw4/shards 2>/dev/null | grep -c '^out_')
df -h /workspace | tail -1
