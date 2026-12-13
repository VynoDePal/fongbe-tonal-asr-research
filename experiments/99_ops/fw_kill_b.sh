#!/bin/bash
P=$(pgrep -f '[r]un_fwft_b.sh' | tr '\n' ' ')
echo WRAPPER_B $P
[ -n "$P" ] && kill -9 $P
sleep 2
echo RESTE $(pgrep -f '[r]un_fwft_b.sh' | tr '\n' ' ')
ps -eo pid,etime,args | grep -E '[f]w_train_ft.py --out runs/fwft[12]' | head -n 3 | cut -c1-140
tail -n 2 /workspace/zindi/logs/fwft1.log | cut -c1-220
ls /workspace/zindi/runs | grep fwft
