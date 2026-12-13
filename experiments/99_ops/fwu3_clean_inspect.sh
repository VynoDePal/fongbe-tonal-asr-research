#!/bin/bash
cd /workspace/zindi
ps -eo args | grep -E '[t]orchrun|[f]w_train_ft|[i]nfer_union|[m]easure_frugality' && { echo PROCESSUS_ACTIF; exit 1; }
[ -s runs/fwft3/best.pt ] && [ -s runs/fwft4/best.pt ] && [ -s runs/fwft1/best.pt ] || { echo BEST_ABSENTS; exit 1; }
du -ch runs/fwft3/state.pt runs/fwft3/last.pt runs/fwft1/state.pt diag_fwx/lp_fx*.pkl 2>/dev/null | tail -n 1
rm -f runs/fwft3/state.pt runs/fwft3/last.pt runs/fwft1/state.pt diag_fwx/lp_fx*.pkl && echo NETTOYAGE_OK
ls runs/fwft1 runs/fwft3 runs/fwft4 diag_fwx
df -h /workspace | tail -1
echo =====
cat scripts/run_jml_avg3h_xsel.sh
echo =====
cat scripts/run_test_xsel_sc.sh
echo =====
cat system_avgsc3h_full/lm.json; echo; ls -la system_avgsc3h_full lm | grep -E 'FULLJ|lm.bin|unigrams' ; cat system_fwu_fw4/sel.json; echo
sha256sum system_avgsc3h_full/lm.bin lm/FULLJ_5.bin lm/AJ_5.bin 2>/dev/null
ls sub_jml_avg3h_xsel sub_w2vclean_xsel 2>/dev/null; wc -l data/Test.csv
