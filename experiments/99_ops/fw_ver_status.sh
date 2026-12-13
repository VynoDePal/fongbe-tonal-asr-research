#!/bin/bash
cd /workspace/zindi
awk '/^DEBUT/{f=1} f' logs/run_fwver.log | cut -c1-3000
echo =====
tail -n 2 logs/fwver_dump.log | cut -c1-300
tail -n 4 logs/fwver_sel.log 2>/dev/null | cut -c1-700
echo =====
ps -eo etime,args | grep -E '[f]w_dump_int8|[s]el_avg70|[g]reedy_boot|[i]nfer_selx_fw|[m]easure_frugality|[c]mp_align' | head -n 2 | cut -c1-160
tail -n 3 logs/frugal_fwver.log 2>/dev/null | cut -c1-300
df -h /workspace | tail -1
