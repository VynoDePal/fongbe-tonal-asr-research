#!/bin/bash
# Etape 1 : XLS-R 1B + InterCTC + Self-Conditioned CTC (caracteres 16/32, syllabes 8/24/40), donnees de w2vsc (358,9 h).
# Tests unitaires, repetition de 10 pas, puis entrainement prevu pour 25 000 pas (plateau, arret anticipe) arrete proprement au pas 5 000
# (etat sauvegarde, la suite reprend avec --resume). Comparaison a pas egal avec les autres modeles. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_x1b; OUT=runs/x1b; mkdir -p $O logs
for f in scx.py test_scx.py train_xlsr1b_sch.py compare_x1b.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
for i in $(seq 1 120); do grep -q '^FIN' logs/dl_xlsr1b.log && break; sleep 30; done
grep -q '^FIN' logs/dl_xlsr1b.log || { echo TELECHARGEMENT_KO; tail -c 400 logs/dl_xlsr1b.log; exit 1; }
ls -la model/xls-r-1b | grep -e bin -e json
[ -s diag_sylh/syl_vocab.json ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 14 ] || [ -e $OUT/state.pt ] || { echo DISQUE_INSUFFISANT; exit 1; }
[ -s $O/inputs_sha256.txt ] || sha256sum diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv model/xls-r-1b/pytorch_model.bin > $O/inputs_sha256.txt
echo REF_C1B; grep -m1 -o "'enc_lr': [^,]*, 'head_lr': [^,]*" logs/c1b.log; grep -m2 -E ' pas (100|200) ' logs/c1b.log | cut -c1-220
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --syl-vocab diag_sylh/syl_vocab.json --sc-taps 16,32 --sc-weight 0.3 --sc-cond 1 --syl-taps 8,24,40 --syl-weight 0.15 --syl-lr 5e-4 --seed 20261206"
if [ ! -e $OUT/state.pt ]; then
  CUDA_VISIBLE_DEVICES=0 python -I scripts/test_scx.py diag_sylh/syl_vocab.json > logs/test_scx.log 2>&1 || { echo TESTS_KO; grep -v -i warn logs/test_scx.log | tail -n 25; exit 1; }
  grep -E '^(config|T[0-9]|TESTS)' logs/test_scx.log | cut -c1-400
  torchrun --standalone --nproc_per_node 2 scripts/train_xlsr1b_sch.py --out runs/x1b_dry --steps 10 --warmup 5 --freeze-steps 0 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/x1b_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/x1b_dry.log | tail -n 30; exit 1; }
  grep -E 'etiquettes corrigees|clips externes|syllabes vocab|train |sc_taps|parametres|batches|pas (1|5|10) |EVAL|FIN' logs/x1b_dry.log | cut -c1-320
  rm -rf runs/x1b_dry; echo DRY_OK $(date -u +%H:%M:%S)
fi
torchrun --standalone --nproc_per_node 2 scripts/train_xlsr1b_sch.py --out $OUT --steps 25000 --plateau --patience 3 --decay-steps 5000 --min-steps 15000 --eval-every 1000 --log-every 100 --workers 6 --halt-at 5000 --resume $COMMON >> logs/x1b.log 2>&1 || { echo TRAIN_KO; grep -v -i warn logs/x1b.log | tail -n 30; exit 1; }
grep -E 'EVAL|stagnation|arret|ARRET|FIN|reprise' logs/x1b.log | cut -c1-300
echo FIN_TRAIN $(date -u +%H:%M:%S)
python3 -I scripts/compare_x1b.py > logs/x1b_compare.log 2>&1; cat logs/x1b_compare.log
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
echo FIN_ETAPE1 $(date -u +%H:%M:%S)
