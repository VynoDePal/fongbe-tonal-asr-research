#!/bin/bash
# Suite de l'etape 1 : reprise de XLS-R 1B SC-CTC + syllabes depuis runs/x1b/state.pt (pas 5000), memes reglages que run_x1b.sh,
# arret propre apres l'evaluation du pas 10 000 (etat sauvegarde). Comparaison a pas egal avec les autres modeles. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_x1b; OUT=runs/x1b
[ -s $OUT/state.pt ] || { echo ETAT_ABSENT; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 8 ] || { echo DISQUE_INSUFFISANT; exit 1; }
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --syl-vocab diag_sylh/syl_vocab.json --sc-taps 16,32 --sc-weight 0.3 --sc-cond 1 --syl-taps 8,24,40 --syl-weight 0.15 --syl-lr 5e-4 --seed 20261206"
torchrun --standalone --nproc_per_node 2 scripts/train_xlsr1b_sch.py --out $OUT --steps 25000 --plateau --patience 3 --decay-steps 5000 --min-steps 15000 --eval-every 1000 --log-every 100 --workers 6 --halt-at 10000 --resume $COMMON >> logs/x1b.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/x1b.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|ARRET|FIN|reprise' logs/x1b.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
python3 -I scripts/compare_x1b.py > logs/x1b_compare.log 2>&1; cat logs/x1b_compare.log
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
echo FIN_10K $(date -u +%H:%M:%S)
