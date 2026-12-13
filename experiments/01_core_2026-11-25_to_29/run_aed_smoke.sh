#!/bin/bash
cd /workspace/zindi
export PYTHONUNBUFFERED=1
mkdir -p diag_aed
[ -e runs/aed_A ] || [ -e runs/aed_B ] && { echo DEJA_PRESENT; exit 1; }
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_AVANT_VERIFIE
sha256sum -c diag_wnb/whisper_best_sha.txt
python -I scripts/test_aed.py > logs/aed_test.log 2>&1
grep -v -i warning logs/aed_test.log | grep -v -e quantiz -e migrat -e '^ ' -e torchao
grep -q TEST_OK logs/aed_test.log || { echo TEST_KO; exit 1; }
echo TESTS_UNITAIRES_OK
# essai de bout en bout : 20 pas, 64 clips de reglage, scoring et INT8 sur 40 clips
rm -rf runs/aed_dry_A runs/aed_dry_B
DRY='--steps 20 --warmup 10 --eval-every 10 --eval-limit 64 --ckpt-steps 20 --log-every 5'
CUDA_VISIBLE_DEVICES=0 taskset -c 0-11 python -I scripts/train_aed.py --mode B --out runs/aed_dry_B $DRY --workers 8 > logs/aed_dry_B.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 12-15 python -I scripts/train_aed.py --mode A --out runs/aed_dry_A $DRY --workers 2 > logs/aed_dry_A.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
[ $R1 = 0 ] && [ $R2 = 0 ] || { echo DRY_TRAIN_KO $R1 $R2; tail -n 25 logs/aed_dry_B.log logs/aed_dry_A.log; exit 1; }
CK='--ckpt A20=runs/aed_dry_A/ckpt_20.pt --ckpt B20=runs/aed_dry_B/ckpt_20.pt'
CUDA_VISIBLE_DEVICES=0 python -I scripts/score_aed.py --nb diag_wnb/nb_smoke.pkl --mem diag_aed/mem_smoke.npy --out diag_aed/sc_smoke.pkl $CK > logs/aed_score_smoke.log 2>&1 || { echo DRY_SCORE_KO; tail -n 25 logs/aed_score_smoke.log; exit 1; }
taskset -c 0-13 python -I scripts/int8_aed.py --sc diag_aed/sc_smoke.pkl --mem diag_aed/mem_smoke.npy --out diag_aed/i8_smoke.pkl --procs 14 $CK > logs/aed_i8_smoke.log 2>&1 || { echo DRY_INT8_KO; tail -n 25 logs/aed_i8_smoke.log; exit 1; }
taskset -c 0-13 python -I scripts/analyze_aed.py --nb diag_wnb/nb_smoke.pkl --sc diag_aed/sc_smoke.pkl --i8 diag_aed/i8_smoke.pkl --smoke --runs runs/aed_dry_A,runs/aed_dry_B --boot 100 --out diag_aed/aed_dry.json > logs/aed_analyze_dry.log 2>&1 || { echo DRY_ANA_KO; tail -n 30 logs/aed_analyze_dry.log; exit 1; }
grep -e FIN_SCORE logs/aed_score_smoke.log | cut -c1-400
echo ESSAI_BOUT_EN_BOUT_OK
# smoke test : 1 500 pas, B sur le GPU 0, A sur le GPU 1, memes lots
CUDA_VISIBLE_DEVICES=0 taskset -c 0-11 python -I scripts/train_aed.py --mode B --out runs/aed_B --workers 8 > logs/aed_B.log 2>&1 &
P1=$!
CUDA_VISIBLE_DEVICES=1 taskset -c 12-15 python -I scripts/train_aed.py --mode A --out runs/aed_A --workers 2 > logs/aed_A.log 2>&1 &
P2=$!
wait $P1; R1=$?; wait $P2; R2=$?
echo FIN_TRAIN $R1 $R2
[ $R1 = 0 ] && [ $R2 = 0 ] || { tail -n 25 logs/aed_B.log logs/aed_A.log; exit 1; }
grep -h EVAL logs/aed_A.log logs/aed_B.log | cut -c1-400
CK=''
for s in 500 1000 1500; do CK="$CK --ckpt A$s=runs/aed_A/ckpt_$s.pt --ckpt B$s=runs/aed_B/ckpt_$s.pt"; done
CUDA_VISIBLE_DEVICES=0 python -I scripts/score_aed.py --nb diag_wnb/nb_all.pkl --mem diag_aed/mem_val.npy --out diag_aed/sc_all.pkl $CK > logs/aed_score_all.log 2>&1 || { echo SCORE_KO; tail -n 25 logs/aed_score_all.log; exit 1; }
grep FIN_SCORE logs/aed_score_all.log | cut -c1-500
taskset -c 0-13 python -I scripts/int8_aed.py --sc diag_aed/sc_all.pkl --mem diag_aed/mem_val.npy --out diag_aed/i8_all.pkl --procs 14 $CK > logs/aed_i8_all.log 2>&1 || { echo INT8_KO; tail -n 25 logs/aed_i8_all.log; exit 1; }
grep FIN_INT8 logs/aed_i8_all.log | cut -c1-300
taskset -c 0-13 python -I scripts/analyze_aed.py --nb diag_wnb/nb_all.pkl --sc diag_aed/sc_all.pkl --i8 diag_aed/i8_all.pkl --tune-from diag_wnb/nb_1000.pkl --out diag_aed/aed_smoke.json > logs/aed_analyze.log 2>&1 || { echo ANA_KO; tail -n 30 logs/aed_analyze.log; exit 1; }
echo FIN_ANALYSE
sha256sum -c diag_wnb/whisper_best_sha.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
echo FIN_TOUT
