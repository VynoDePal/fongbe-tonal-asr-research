#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_aed
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
sha256sum -c diag_wnb/whisper_best_sha.txt
for c in perm silence; do
  CUDA_VISIBLE_DEVICES=0 python -I scripts/aed_wscore_cond.py --cond $c --nb diag_wnb/nb_smoke.pkl --out diag_aed/ws_"$c"_smoke.pkl > logs/aed_ws_"$c"_smoke.log 2>&1 || { echo WS_SMOKE_KO $c; tail -n 25 logs/aed_ws_"$c"_smoke.log; exit 1; }
done
taskset -c 0-13 python -I scripts/aed_signal_analyze.py --nb diag_wnb/nb_smoke.pkl --wa diag_wnb/ws_smoke.pkl --ws diag_aed/ws_silence_smoke.pkl --wp diag_aed/ws_perm_smoke.pkl --boot 100 --out diag_aed/signal_smoke.json > logs/aed_signal_smoke.log 2>&1 || { echo ANA_SMOKE_KO; tail -n 30 logs/aed_signal_smoke.log; exit 1; }
echo SMOKE_OK
CUDA_VISIBLE_DEVICES=0 taskset -c 0-6 python -I scripts/aed_wscore_cond.py --cond perm --nb diag_wnb/nb_all.pkl --out diag_aed/ws_perm_all.pkl > logs/aed_ws_perm_all.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 7-13 python -I scripts/aed_wscore_cond.py --cond silence --nb diag_wnb/nb_all.pkl --out diag_aed/ws_silence_all.pkl > logs/aed_ws_silence_all.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_WS $R1 $R2
if [ $R1 != 0 ] || [ $R2 != 0 ]; then tail -n 20 logs/aed_ws_perm_all.log logs/aed_ws_silence_all.log; exit 1; fi
grep -h FIN_WSCORE logs/aed_ws_perm_all.log logs/aed_ws_silence_all.log
taskset -c 0-13 python -I scripts/aed_signal_analyze.py --nb diag_wnb/nb_all.pkl --wa diag_wnb/ws_all.pkl --ws diag_aed/ws_silence_all.pkl --wp diag_aed/ws_perm_all.pkl --tune-from diag_wnb/nb_1000.pkl --out diag_aed/signal_holdout.json > logs/aed_signal_holdout.log 2>&1 || { echo ANA_KO; tail -n 30 logs/aed_signal_holdout.log; exit 1; }
echo FIN_SIGNAL
taskset -c 15 python -I scripts/aed_feasibility.py --out diag_aed/feasibility.json > logs/aed_feas.log 2>&1 || { echo FEAS_KO; tail -n 30 logs/aed_feas.log; }
echo FIN_FEAS
sha256sum -c diag_wnb/whisper_best_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
