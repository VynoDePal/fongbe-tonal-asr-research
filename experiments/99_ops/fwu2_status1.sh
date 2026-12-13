#!/bin/bash
cd /workspace/zindi
cut -c1-700 logs/run_fwunion.log
echo =====
tail -n 2 logs/fwu2_dump.log 2>/dev/null | cut -c1-300
tail -n 2 logs/fwu2_nb.log 2>/dev/null | cut -c1-300
echo =====
ps -eo etime,args | grep -E '[f]w_dump_int8|[w]nb_prepare|[u]nion_sel2|[i]nfer_union|[m]easure_frugality' | head -n 2 | cut -c1-160
df -h /workspace | tail -1
