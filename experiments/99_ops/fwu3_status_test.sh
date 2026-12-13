#!/bin/bash
cd /workspace/zindi
cut -c1-400 logs/run_test_union.log
echo =====
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
ls sub_union_fw4/shards | grep -c '^out_'
for j in 0 7 13; do grep -vi -e warn -e TypedStorage -e device=storage sub_union_fw4/shards/log_$j.txt 2>/dev/null | tail -n 2 | cut -c1-200; done
uptime
df -h /workspace | tail -1
