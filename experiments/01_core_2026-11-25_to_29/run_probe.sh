#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_probe
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
python -I scripts/probe_split.py --out diag_probe/split.json > logs/probe_split.log 2>&1 || { echo SPLIT_KO; tail -n 20 logs/probe_split.log; exit 1; }
cat logs/probe_split.log
# essai court
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/probe_extract.py --set val --limit 40 --out diag_probe/s_val > logs/probe_s_val.log 2>&1 &
P1=$!
( CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/probe_extract.py --set A --limit 30 --out diag_probe/s_A > logs/probe_s_A.log 2>&1 && CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/probe_extract.py --set B --limit 30 --out diag_probe/s_B > logs/probe_s_B.log 2>&1 ) &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 = 0 ] && [ $R2 = 0 ] || { echo SMOKE_EXTRACT_KO; tail -n 20 logs/probe_s_val.log logs/probe_s_A.log logs/probe_s_B.log; exit 1; }
grep -h FIN_EXTRACT logs/probe_s_val.log logs/probe_s_A.log logs/probe_s_B.log
CUDA_VISIBLE_DEVICES=0 python -I scripts/probe_train.py --val diag_probe/s_val --train A=diag_probe/s_A --train B=diag_probe/s_B --wd 1e-3,1e-2 --out diag_probe/s_probes.pkl > logs/probe_s_train.log 2>&1 || { echo SMOKE_TRAIN_KO; tail -n 20 logs/probe_s_train.log; exit 1; }
python -I scripts/probe_analyze.py --split diag_probe/split.json --val diag_probe/s_val --probes diag_probe/s_probes.pkl --boot 100 --out diag_probe/s_analyse.json > logs/probe_s_analyze.log 2>&1 || { echo SMOKE_ANA_KO; tail -n 30 logs/probe_s_analyze.log; exit 1; }
grep -e ALIGN -e FIN logs/probe_s_analyze.log | cut -c1-600
echo SMOKE_OK
# calcul complet (ensemble de confirmation jamais extrait)
( CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/probe_extract.py --set val --out diag_probe/val > logs/probe_val.log 2>&1 && CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 python -I scripts/probe_extract.py --set B --out diag_probe/B > logs/probe_B.log 2>&1 ) &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 python -I scripts/probe_extract.py --set A --out diag_probe/A > logs/probe_A.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_EXTRACT $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || { tail -n 20 logs/probe_val.log logs/probe_B.log logs/probe_A.log; exit 1; }
grep -h FIN_EXTRACT logs/probe_val.log logs/probe_A.log logs/probe_B.log
CUDA_VISIBLE_DEVICES=0 python -I scripts/probe_train.py --val diag_probe/val --train A=diag_probe/A --train B=diag_probe/B --out diag_probe/probes.pkl > logs/probe_train.log 2>&1 || { echo TRAIN_KO; tail -n 20 logs/probe_train.log; exit 1; }
grep -c sonde logs/probe_train.log
python -I scripts/probe_analyze.py --split diag_probe/split.json --val diag_probe/val --probes diag_probe/probes.pkl --out diag_probe/analyse.json > logs/probe_analyze.log 2>&1 || { echo ANA_KO; tail -n 30 logs/probe_analyze.log; exit 1; }
echo FIN_ANALYSE
sha256sum -c diag_wnb/whisper_best_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
