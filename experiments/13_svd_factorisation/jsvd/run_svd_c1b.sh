#!/bin/bash
# Test de factorisation SVD du CTC 1B fine-tune (runs/c1b/best.pt) sans reentrainement : qualite (glouton + bootstrap, KenLM AJ_5 + bootstrap)
# face au CTC 1B d'origine pour rho 0.8/0.6/0.5/0.4, et vitesse/taille INT8 sur un coeur CPU. Source en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_svd; mkdir -p $O logs
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
[ -s runs/c1b/best.pt ] && [ -s lm/val_logprobs_c1b.pkl ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 3 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum runs/c1b/best.pt lm/val_logprobs_c1b.pkl > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
taskset -c 2 python -I scripts/svd_cpu.py 1.0,0.8,0.6,0.5,0.4 5 > logs/svd_cpu.log 2>&1 &
PC=$!
taskset -c 4-9 python -I scripts/svd_dump.py --rhos 0.8,0.5 --gpu 0 > logs/svd_dump0.log 2>&1 &
P0=$!
taskset -c 10-15 python -I scripts/svd_dump.py --rhos 0.6,0.4 --gpu 1 > logs/svd_dump1.log 2>&1 &
P1=$!
wait $P0 || { echo DUMP0_KO; tail -n 20 logs/svd_dump0.log; exit 1; }
wait $P1 || { echo DUMP1_KO; tail -n 20 logs/svd_dump1.log; exit 1; }
grep -h -E '^(svd|RHO|ecrit)' logs/svd_dump0.log logs/svd_dump1.log | cut -c1-300
echo FIN_DUMP $(date -u +%H:%M:%S)
M="c1b=lm/val_logprobs_c1b.pkl s80=lm/val_logprobs_c1b_svd80.pkl s60=lm/val_logprobs_c1b_svd60.pkl s50=lm/val_logprobs_c1b_svd50.pkl s40=lm/val_logprobs_c1b_svd40.pkl"
python3 -I scripts/greedy_boot.py c1b $M $O/greedy_vs_c1b.json > logs/svd_greedy.log 2>&1 || { echo GREEDY_KO; tail -n 20 logs/svd_greedy.log; exit 1; }
grep GLOUTON logs/svd_greedy.log | cut -c1-900
taskset -c 0-1,3-13 python -I scripts/eval_lm_boot.py --models $(echo $M | tr ' ' ',') --ref c1b --lm lm/AJ_5.bin --uni lm/AJ.unigrams.txt --procs 13 --out $O/eval_AJ5_vs_c1b.json > logs/svd_eval.log 2>&1 || { echo EVAL_KO; tail -n 20 logs/svd_eval.log; exit 1; }
grep -E '^RES|FIN_EVAL' logs/svd_eval.log | cut -c1-1500
wait $PC || { echo CPU_KO; tail -n 20 logs/svd_cpu.log; }
grep -E '^CPU' logs/svd_cpu.log
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
