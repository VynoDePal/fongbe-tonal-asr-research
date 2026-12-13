#!/bin/bash
echo WRAPPER_PIDS $(pgrep -f '[r]un_fwft.sh' | tr '\n' ' ')
ps -eo pid,ppid,etime,args | grep -E '[r]un_fwft|[t]orchrun|[f]w_train_ft' | cut -c1-170
echo =====
tail -n 2 /workspace/zindi/logs/fwft1.log | cut -c1-220
echo =====
tail -n 3 /workspace/zindi/logs/run_fwft.log | cut -c1-200
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
