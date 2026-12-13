#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_tone
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
python -I scripts/tone_lib.py > logs/tone_selftest.log 2>&1; cat logs/tone_selftest.log
grep -q SELFTEST_OK logs/tone_selftest.log || { echo SELFTEST_KO; exit 1; }
# essai court
taskset -c 0-13 python -I scripts/tone_frames.py --meta diag_probe/val_meta.pkl --out diag_tone/s_val --limit 40 > logs/tone_s_val.log 2>&1 || { echo S_FR_KO; tail -n 20 logs/tone_s_val.log; exit 1; }
taskset -c 0-13 python -I scripts/tone_frames.py --meta diag_probe/A_meta.pkl --out diag_tone/s_A --limit 200 > logs/tone_s_A.log 2>&1 || { echo S_FR_KO; tail -n 20 logs/tone_s_A.log; exit 1; }
grep -h FIN_FRAMES logs/tone_s_val.log logs/tone_s_A.log
python -I scripts/tone_classify.py --val-frames diag_tone/s_val --train-frames diag_tone/s_A --smoke --sweep-clips 200 --out diag_tone/s_probes.pkl > logs/tone_s_classify.log 2>&1 || { echo S_CL_KO; tail -n 30 logs/tone_s_classify.log; exit 1; }
python -I scripts/probe_analyze.py --split diag_probe/split.json --val diag_probe/val --probes diag_tone/s_probes.pkl --boot 100 --out diag_tone/s_analyse.json > logs/tone_s_analyze.log 2>&1 || { echo S_ANA_KO; tail -n 30 logs/tone_s_analyze.log; exit 1; }
taskset -c 15 python -I scripts/tone_rtf.py --models diag_tone/s_probes_models.pkl --n 10 > logs/tone_s_rtf.log 2>&1 || { echo S_RTF_KO; tail -n 20 logs/tone_s_rtf.log; exit 1; }
grep -h -e FIN_CLASSIFY -e FIN_PROBE -e FIN_RTF logs/tone_s_classify.log logs/tone_s_analyze.log logs/tone_s_rtf.log | cut -c1-600
echo SMOKE_OK
# calcul complet
taskset -c 0-13 python -I scripts/tone_frames.py --meta diag_probe/val_meta.pkl --out diag_tone/val > logs/tone_val.log 2>&1 || { echo FR_KO; tail -n 20 logs/tone_val.log; exit 1; }
taskset -c 0-13 python -I scripts/tone_frames.py --meta diag_probe/A_meta.pkl --out diag_tone/A > logs/tone_A.log 2>&1 || { echo FR_KO; tail -n 20 logs/tone_A.log; exit 1; }
grep -h FIN_FRAMES logs/tone_val.log logs/tone_A.log
python -I scripts/tone_classify.py --val-frames diag_tone/val --train-frames diag_tone/A --out diag_tone/tone_probes.pkl > logs/tone_classify.log 2>&1 || { echo CL_KO; tail -n 30 logs/tone_classify.log; exit 1; }
python -I scripts/probe_analyze.py --split diag_probe/split.json --val diag_probe/val --probes diag_tone/tone_probes.pkl --out diag_tone/analyse.json > logs/tone_analyze.log 2>&1 || { echo ANA_KO; tail -n 30 logs/tone_analyze.log; exit 1; }
taskset -c 15 python -I scripts/tone_rtf.py --models diag_tone/tone_probes_models.pkl --n 200 > logs/tone_rtf.log 2>&1 || { echo RTF_KO; tail -n 20 logs/tone_rtf.log; }
echo FIN_ANALYSE
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
