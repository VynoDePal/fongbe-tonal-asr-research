#!/bin/bash
cd /workspace/zindi
cut -c1-700 logs/run_fwu4.log
echo =====
ls diag_fwu4 runs | grep -E 'avg|nb_|json' | head -40
tail -n 2 logs/fwu4_dump_avg50.log logs/fwu4_dump_avg30.log logs/fwu4_dump_int8.log 2>/dev/null | cut -c1-200
ps -eo etime,args | grep -E '[f]w_dump|[w]nb_prepare|[u]nion_sel4|[f]w_avg|[f]w_check|[g]reedy' | head -n 2 | cut -c1-160
df -h /workspace | tail -1
