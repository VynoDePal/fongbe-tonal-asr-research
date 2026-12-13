#!/bin/bash
cd /workspace/zindi
awk '/^DEBUT_FRUGAL/{f=1} f' logs/run_fwunion_wcl.log | cut -c1-900
echo =====
grep -v -i -e TypedStorage -e device=storage logs/frugal_fwu3.log 2>/dev/null | tail -n 7 | cut -c1-300
echo =====
cut -c1-300 logs/test_union_wcl_fw4.log 2>/dev/null
echo PROCESSUS $(ps -eo args | grep -c '[i]nfer_union')
ps -eo etime,args | grep -E '[m]easure_frugality' | head -n 1 | cut -c1-120
df -h /workspace | tail -1
