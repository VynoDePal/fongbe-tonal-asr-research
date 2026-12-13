#!/bin/bash
cd /workspace/zindi
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
echo SORTIES $(ls sub_union_fw4/shards | grep -c '^out_')
awk '/^DEBUT/{f=1} f' logs/run_test_union.log | cut -c1-600
for j in $(seq 0 13); do [ -s sub_union_fw4/shards/stats_$j.json ] && echo STATS $j $(cat sub_union_fw4/shards/stats_$j.json); done
uptime
df -h /workspace | tail -1
