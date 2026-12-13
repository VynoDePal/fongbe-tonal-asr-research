#!/bin/bash
# Essais Omni 300M + SC-CTC + syllabes, 8 000 pas, reglages et lots de B1, donnees de w2vsc (358,9 h) :
# A = depart omniASR-W2V-300M (GPU 0) et B = depart omniASR-CTC-300M-v2 (GPU 1) en parallele, tete de brouillons caracteres partagee ;
# puis C = meilleur depart avec tete dediee aux brouillons caracteres (2 GPU). Comparaison a pas egal. Sources en lecture seule.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_omsc; mkdir -p $O logs
for f in omni_sc.py test_omsc.py train_omsc.py compare_omni.py choose_omni.py ctc_model.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
for d in runs/omA runs/omB runs/omC; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
[ -s model/omniASR-W2V-300M.pt ] && [ -s model/omniASR-CTC-300M-v2.pt ] && [ -s diag_sylh/syl_vocab.json ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 10 ] || { echo DISQUE_INSUFFISANT; exit 1; }
sha256sum model/omniASR-W2V-300M.pt model/omniASR-CTC-300M-v2.pt diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv > $O/inputs_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--steps 8000 --eff-batches 2 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --syl-vocab diag_sylh/syl_vocab.json --sc-taps 8,16 --sc-weight 0.3 --sc-cond 1 --syl-taps 4,12,20 --syl-weight 0.15 --syl-lr 5e-4 --seed 20261206"
CUDA_VISIBLE_DEVICES=0 python -I scripts/test_omsc.py diag_sylh/syl_vocab.json > logs/test_omsc.log 2>&1 || { echo TESTS_KO; grep -v -i warn logs/test_omsc.log | tail -n 25; exit 1; }
grep -E '^(T[0-9]|TESTS)' logs/test_omsc.log | cut -c1-400
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node 1 scripts/train_omsc.py --out runs/om_dry1 --init-from model/omniASR-W2V-300M.pt $COMMON --steps 10 --warmup 5 --freeze-steps 0 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 > logs/om_dry1.log 2>&1 || { echo DRY1_KO; grep -v -i warn logs/om_dry1.log | tail -n 30; exit 1; }
grep -E 'etiquettes|clips externes|syllabes vocab|train |init depuis|parametres|batches|pas (1|5|10) |EVAL|FIN' logs/om_dry1.log | cut -c1-320
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node 2 scripts/train_omsc.py --out runs/om_dry2 --init-from model/omniASR-CTC-300M-v2.pt $COMMON --char-head dedicated --steps 10 --warmup 5 --freeze-steps 0 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 > logs/om_dry2.log 2>&1 || { echo DRY2_KO; grep -v -i warn logs/om_dry2.log | tail -n 30; exit 1; }
grep -E 'init depuis|parametres|batches|pas (1|10) |EVAL|FIN' logs/om_dry2.log | cut -c1-320
rm -rf runs/om_dry1 runs/om_dry2; echo DRY_OK $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 taskset -c 0-7 torchrun --standalone --nproc_per_node 1 scripts/train_omsc.py --out runs/omA --init-from model/omniASR-W2V-300M.pt $COMMON > logs/omA.log 2>&1 &
PA=$!
sleep 20
CUDA_VISIBLE_DEVICES=1 taskset -c 8-15 torchrun --standalone --nproc_per_node 1 scripts/train_omsc.py --out runs/omB --init-from model/omniASR-CTC-300M-v2.pt $COMMON > logs/omB.log 2>&1 &
PB=$!
wait $PA || { echo TRAIN_A_KO; grep -v -i warn logs/omA.log | tail -n 30; }
wait $PB || { echo TRAIN_B_KO; grep -v -i warn logs/omB.log | tail -n 30; }
[ -s runs/omA/last.pt ] && [ -s runs/omB/last.pt ] || { echo AB_INCOMPLET; exit 1; }
echo FIN_AB $(date -u +%H:%M:%S)
python3 -I scripts/compare_omni.py > logs/omsc_compare.log 2>&1; cat logs/omsc_compare.log
read INIT WIN SA SB < <(python3 -I scripts/choose_omni.py)
echo CHOIX $WIN init $INIT critere_A $SA critere_B $SB
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 4 ] || { echo DISQUE_INSUFFISANT_C; exit 1; }
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node 2 scripts/train_omsc.py --out runs/omC --init-from $INIT $COMMON --char-head dedicated > logs/omC.log 2>&1 || { echo TRAIN_C_KO; grep -v -i warn logs/omC.log | tail -n 30; exit 1; }
echo FIN_C $(date -u +%H:%M:%S)
python3 -I scripts/compare_omni.py > logs/omsc_compare.log 2>&1; cat logs/omsc_compare.log
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
