#!/bin/bash
cd /workspace/zindi
awk '/^ESSAI_OK/{f=1} f' logs/run_fwver.log | cut -c1-1500
echo =====
grep -v -i -e TypedStorage -e device=storage logs/frugal_fwver.log 2>/dev/null | tail -n 8 | cut -c1-300
echo =====
ps -eo etime,args | grep -E '[i]nfer_selx_fw|[m]easure_frugality' | head -n 2 | cut -c1-160
ls diag_fwver
df -h /workspace | tail -1
