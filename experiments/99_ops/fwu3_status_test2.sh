#!/bin/bash
cd /workspace/zindi
awk '/^DEBUT/{f=1} f' logs/run_test_union.log | cut -c1-600
echo =====
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
echo SORTIES $(ls sub_union_fw4/shards | grep -c '^out_')
for j in $(seq 0 13); do [ -s sub_union_fw4/shards/out_$j.csv ] || { grep -vi -e warn -e TypedStorage -e device=storage sub_union_fw4/shards/log_$j.txt 2>/dev/null | tail -n 2 | cut -c1-200; }; done
uptime
df -h /workspace | tail -1
