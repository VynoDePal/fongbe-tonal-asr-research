#!/bin/bash
cd /workspace/zindi
awk '/^DEBUT_TEST/{f=1} f' logs/test_union_wcl_fw4.log 2>/dev/null | cut -c1-400
echo =====
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
echo SORTIES $(ls sub_union_wcl_fw4/shards 2>/dev/null | grep -c '^out_')
ps -eo etime,time,stat,args | grep '[i]nfer_union' | cut -c1-60 | head -n 3
tail -n 3 logs/run_fwunion_wcl.log | cut -c1-300
free -g | head -2
uptime
df -h /workspace | tail -1
