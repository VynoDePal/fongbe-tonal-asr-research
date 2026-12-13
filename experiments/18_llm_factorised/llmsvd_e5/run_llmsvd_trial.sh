#!/bin/bash
# Etape 1 : factorisation SVD d'omniASR LLM 300M v2 (6 couches 0,2,4,6,9,11 ; rho 0.2 ; trames x2 ; syllabes tonales) sur les vrais
# poids, verification de la reimplementation contre fairseq2, puis essai a blanc (10 pas) et essai de 500 pas. Aucune soumission ni
# aucun systeme existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_llmsvd; OUT=runs/llmsvd; TR=runs/llmsvd_trial; OV=/workspace/omni-venv/bin/python
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python|/workspace/omni-venv/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; exit 1; }
for d in $OUT $TR runs/llmsvd_dry; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
for f in llmsvd_model.py llmsvd_ref.py llmsvd_build.py train_llmsvd.py ctc_model.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -x $OV ] && [ -s model/omniASR-LLM-300M-v2.pt ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] || { echo ENTREES_ABSENTES; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ "$F" -ge 10 ] || { echo DISQUE_INSUFFISANT; exit 1; }
mkdir -p $O $OUT logs
echo "703105f3e4612a030110a1ba1ae419d5d4f75c6dc10175a38b2ddbb4bdf3817b  model/omniASR-LLM-300M-v2.pt" | sha256sum -c || { echo MODELE_SHA_KO; exit 1; }
sha256sum diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv > $O/inputs_trial_sha256.txt
echo DEBUT $(date -u +%H:%M:%S)
CUDA_VISIBLE_DEVICES=0 $OV -I scripts/llmsvd_ref.py --out $O/ref_loss.json > logs/llmsvd_ref.log 2>&1 || { echo REF_KO; grep -v -i warn logs/llmsvd_ref.log | tail -n 30; exit 1; }
grep -E 'INFO|REF |FIN' logs/llmsvd_ref.log | cut -c1-400
CUDA_VISIBLE_DEVICES=0 $OV -I scripts/llmsvd_build.py --ref $O/ref_loss.json --out $OUT/init.pt --report $O/build.json --keep 0,2,4,6,9,11 --rho 0.2 --stack 2 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv > logs/llmsvd_build.log 2>&1 || { echo BUILD_KO; grep -v -i warn logs/llmsvd_build.log | tail -n 40; exit 1; }
grep -E '^[0-9:]+ (ENC|VERIF|VARIANTE|GLOUTON|VOCAB|ALLER|INIT|TAILLE|SAUVE)' logs/llmsvd_build.log | cut -c1-700
echo FIN_BUILD $(date -u +%H:%M:%S)
COMMON="--init $OUT/init.pt --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --max-sec 60 --max-utt 30 --enc-lr 3e-5 --dec-lr 1e-4 --new-lr 5e-4 --seed 20261207 --ckpt 1"
torchrun --standalone --nproc_per_node 2 scripts/train_llmsvd.py --out runs/llmsvd_dry --steps 10 --freeze-steps 0 --warmup 5 --eval-every 10 --eval-limit 8 --log-every 2 --workers 4 $COMMON > logs/llmsvd_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/llmsvd_dry.log | tail -n 40; exit 1; }
grep -E 'train |ORACLE|parametres|pas |EVAL|ALIGN|EXEMPLE|FIN' logs/llmsvd_dry.log | cut -c1-400
rm -rf runs/llmsvd_dry; echo DRY_OK $(date -u +%H:%M:%S)
torchrun --standalone --nproc_per_node 2 scripts/train_llmsvd.py --out $TR --steps 500 --freeze-steps 100 --warmup 100 --eval-every 250 --log-every 25 --workers 6 $COMMON > logs/llmsvd_trial.log 2>&1 || { echo TRIAL_KO; grep -v -i warn logs/llmsvd_trial.log | tail -n 40; exit 1; }
grep -E 'train |ORACLE|pas |EVAL|ALIGN|EXEMPLE|meilleur|FIN' logs/llmsvd_trial.log | cut -c1-400
sha256sum -c $O/inputs_trial_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done_trial; echo FIN_TOUT $(date -u +%H:%M:%S)
