#!/bin/bash
cd /workspace/zindi
awk '/^ESSAI_OK/{f=1} f' logs/run_fwunion.log | cut -c1-1500
echo =====
grep -v -i -e TypedStorage -e device=storage logs/frugal_fwu2.log 2>/dev/null | tail -n 8 | cut -c1-300
echo =====
cat logs/fwu2_frugal_stats.json 2>/dev/null; echo
ps -eo etime,args | grep -E '[i]nfer_union|[m]easure_frugality' | head -n 2 | cut -c1-160
df -h /workspace | tail -1
