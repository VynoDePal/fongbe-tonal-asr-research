#!/bin/bash
# Entrainement long du LLM factorise (omniASR LLM 300M v2 : 6 couches 0,2,4,6,9,11 ; SVD rho 0.2 ; trames x2 ; syllabes tonales) depuis
# runs/llmsvd/init.pt : 20 000 pas au plus, plateau patience 3, decroissance sur 4000 pas, au moins 6000 pas, evaluation tous les 1000 pas.
# Relancable (runs/llmsvd_long/state.pt). Un coeur physique est reserve a la mesure de frugalite INT8 (pas 2000 puis meilleur final).
# Aucune soumission ni aucun systeme existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_llmsvd; OUT=runs/llmsvd_long
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python|/workspace/omni-venv/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
[ -e $OUT ] && [ ! -e $OUT/state.pt ] && { echo DEJA_PRESENT_SANS_ETAT; exit 1; }
for f in train_llmsvd_long.py llmsvd_model.py ctc_model.py infer_llmsvd.py export_llmsvd.py compare_llmsvd.py llmsvd_cpus.py run_llmsvd_frug.sh; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s runs/llmsvd/init.pt ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] && [ -s val_check.csv ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 12 ] || [ -e $OUT/state.pt ] || { echo DISQUE_INSUFFISANT; exit 1; }
mkdir -p $O logs
[ -s $O/inputs_long_sha256.txt ] || sha256sum runs/llmsvd/init.pt diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv > $O/inputs_long_sha256.txt
read MEAS TRAIN CORE <<< $(python3 -I scripts/llmsvd_cpus.py)
echo CPUS mesure $MEAS coeur $CORE entrainement $TRAIN
echo DEBUT $(date -u +%H:%M:%S)
if [ ! -e logs/run_llmsvd_frug_s2000.log ]; then setsid nohup bash scripts/run_llmsvd_frug.sh $MEAS $CORE 2000 s2000 > logs/run_llmsvd_frug_s2000.log 2>&1 < /dev/null & echo SURVEILLANCE_S2000_LANCEE; fi
COMMON="--init runs/llmsvd/init.pt --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --max-sec 60 --max-utt 30 --enc-lr 3e-5 --dec-lr 1e-4 --new-lr 5e-4 --seed 20261207 --ckpt 1"
taskset -c $TRAIN torchrun --standalone --nproc_per_node 2 scripts/train_llmsvd_long.py --out $OUT --steps 20000 --freeze-steps 300 --warmup 300 --eval-every 1000 --log-every 100 --workers 5 --plateau --patience 3 --decay-steps 4000 --min-steps 6000 --resume $COMMON >> logs/llmsvd_long.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/llmsvd_long.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|FIN|reprise' logs/llmsvd_long.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
python3 -I scripts/compare_llmsvd.py > logs/llmsvd_compare.log 2>&1; cat logs/llmsvd_compare.log
for i in $(seq 240); do grep -q -E 'FIN_FRUG|KO|ABSENT|ARRETE|DEPASSE' logs/run_llmsvd_frug_s2000.log 2>/dev/null && break; sleep 30; done
cat logs/run_llmsvd_frug_s2000.log
bash scripts/run_llmsvd_frug.sh $MEAS $CORE 0 final > logs/run_llmsvd_frug_final.log 2>&1; cat logs/run_llmsvd_frug_final.log
sha256sum -c $O/inputs_long_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done_long; echo FIN_TOUT $(date -u +%H:%M:%S)
