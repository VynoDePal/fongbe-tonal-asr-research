#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
sha256sum runs/whisper/best.pt > diag_wnb/whisper_best_sha.txt
# essai court (40 clips) pour valider l'analyse
taskset -c 0-13 python -I scripts/wnb_prepare.py --limit 40 --procs 14 --out diag_wnb/nb_smoke.pkl > logs/wnb_prepare_smoke.log 2>&1 || { echo PREP_SMOKE_KO; tail -n 20 logs/wnb_prepare_smoke.log; exit 1; }
CUDA_VISIBLE_DEVICES=0 python -I scripts/wnb_whisper_score.py --nb diag_wnb/nb_smoke.pkl --out diag_wnb/ws_smoke.pkl > logs/wnb_wscore_smoke.log 2>&1 || { echo WS_SMOKE_KO; tail -n 25 logs/wnb_wscore_smoke.log; exit 1; }
taskset -c 0-13 python -I scripts/wnb_analyze.py --nb diag_wnb/nb_smoke.pkl --ws diag_wnb/ws_smoke.pkl --boot 200 --out diag_wnb/wnb_smoke.json > logs/wnb_analyze_smoke.log 2>&1 || { echo ANA_SMOKE_KO; tail -n 30 logs/wnb_analyze_smoke.log; exit 1; }
echo SMOKE_OK
# echantillon de 1000 clips (700 generaux + 300 religieux, graine 0)
taskset -c 0-13 python -I scripts/wnb_prepare.py --procs 14 --out diag_wnb/nb_1000.pkl > logs/wnb_prepare_1000.log 2>&1 || { echo PREP_KO; tail -n 20 logs/wnb_prepare_1000.log; exit 1; }
grep FIN_PREPARE logs/wnb_prepare_1000.log
CUDA_VISIBLE_DEVICES=0 python -I scripts/wnb_whisper_score.py --nb diag_wnb/nb_1000.pkl --out diag_wnb/ws_1000.pkl > logs/wnb_wscore_1000.log 2>&1 || { echo WS_KO; tail -n 25 logs/wnb_wscore_1000.log; exit 1; }
grep FIN_WSCORE logs/wnb_wscore_1000.log
taskset -c 0-13 python -I scripts/wnb_analyze.py --nb diag_wnb/nb_1000.pkl --ws diag_wnb/ws_1000.pkl --out diag_wnb/wnb_1000.json > logs/wnb_analyze_1000.log 2>&1 || { echo ANA_KO; tail -n 30 logs/wnb_analyze_1000.log; exit 1; }
echo FIN_ANALYSE_1000
sha256sum -c diag_wnb/whisper_best_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
