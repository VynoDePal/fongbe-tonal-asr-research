#!/bin/bash
# Systemes avg70 + verificateur XLS-R INT8 : A (reglage actuel) et C (choix sur le reglage), essai 4 clips puis mesure officielle en parallele.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
for S in A C; do
  D=system_xlsr_sel$S
  mkdir -p $D
  for f in model_int8.pt config.json vocab.json; do [ -e $D/$f ] || ln system_xlsr_sel/$f $D/$f; done
done
echo '{"margin_max": 0.45702280932724904, "a": 0.5, "b": 0.5, "lam": 0.3, "K": 16}' > system_xlsr_selA/sel.json
echo '{"margin_max": 0.6844, "a": 1.0, "b": 0.0, "lam": 2.0, "K": 16}' > system_xlsr_selC/sel.json
du -sbL system_xlsr_selA system_xlsr_selC system_w2vavg70_full
head -5 val_check.csv > logs/xsel_smoke_in.csv
taskset -c 4 python -I scripts/infer_selx.py --csv logs/xsel_smoke_in.csv --root data --output logs/xsel_smoke_out.csv --weights system_w2vavg70_full --kd system_xlsr_selC --stats logs/xsel_smoke_stats.json > logs/xsel_smoke.log 2>&1 || { echo SMOKE_KO; tail -n 20 logs/xsel_smoke.log; exit 1; }
cat logs/xsel_smoke_stats.json; echo; wc -l logs/xsel_smoke_out.csv
echo FIN_SMOKE
taskset -c 2 python -I official/measure_frugality.py --weights system_w2vavg70_full --weights system_xlsr_selA --command 'python -I scripts/infer_selx.py --csv {csv} --root {root} --output {output} --weights system_w2vavg70_full --kd system_xlsr_selA' --csv val_check.csv --root data --report logs/frugal_xselA.json --allow-network > logs/frugal_xselA.log 2>&1 &
PA=$!
taskset -c 3 python -I official/measure_frugality.py --weights system_w2vavg70_full --weights system_xlsr_selC --command 'python -I scripts/infer_selx.py --csv {csv} --root {root} --output {output} --weights system_w2vavg70_full --kd system_xlsr_selC' --csv val_check.csv --root data --report logs/frugal_xselC.json --allow-network > logs/frugal_xselC.log 2>&1 &
PC=$!
wait $PA; echo FIN_A rc=$?
wait $PC; echo FIN_C rc=$?
sha256sum -c logs/xlsr_ext_best_sha256.txt
echo FIN_TOUT
