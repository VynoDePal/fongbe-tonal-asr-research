#!/bin/bash
cd /workspace/zindi
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
echo SORTIES $(ls sub_union_fw4/shards | grep -c '^out_')
ps -eo pid,etime,time,rss,stat,args | grep '[i]nfer_union' | cut -c1-110
sleep 20
echo APRES_20S
ps -eo pid,time,stat,args | grep '[i]nfer_union' | cut -c1-60
free -g | head -2
for j in 0 3 13; do echo LOG $j; tail -c 400 sub_union_fw4/shards/log_$j.txt; echo; done
uptime
