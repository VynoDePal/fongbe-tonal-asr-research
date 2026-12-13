#!/bin/bash
cd /workspace/zindi
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
echo SORTIES $(ls sub_union_fw4/shards | grep -c '^out_')
ps -eo pid,etime,time,rss,args | grep '[i]nfer_union' | cut -c1-90 | head -n 14
free -g | head -2
uptime
tail -n 3 logs/run_test_union.log | cut -c1-300
