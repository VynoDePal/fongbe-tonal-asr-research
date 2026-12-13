#!/bin/bash
cd /workspace/zindi
grep -E 'EVAL|stagnation|arret|FIN|meilleur sauvegarde' logs/fwft4.log | tail -n 5 | cut -c1-300
echo =====
awk '/^FIN_FINITION/{f=1} f' logs/run_fwft3.log | grep -v -E '^PAS [0-9]+ |^   NOUVEAU|^MEILLEUR' | cut -c1-3000
echo =====
ls diag_fwft3 2>/dev/null
ps -eo etime,args | grep -E '[f]w_dump_val|[g]reedy_boot|[e]val_lm_boot|[w]nb_prepare|[s]el_avg70|[c]mp_align|[f]w_train_ft' | head -n 2 | cut -c1-160
df -h /workspace | tail -1
