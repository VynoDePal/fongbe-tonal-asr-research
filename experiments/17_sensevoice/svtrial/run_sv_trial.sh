#!/bin/bash
# Etape 2 SenseVoiceSmall : essai a blanc de 10 pas puis essai de 500 pas (encodeur gele 100 pas puis libere, echauffement 100),
# evaluation complete aux pas 250 et 500 : pertes caracteres et syllabes, alignement (part de trames non blanches, rapport de
# longueur hypothese/reference, sorties vides), clips infaisables a 30 ms. Aucune soumission ni aucun systeme existant modifie.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
set -u
O=diag_svtrial; OUT=runs/sv_trial
for d in $O $OUT runs/sv_dry; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; ps -eo args | grep -E '^(python|torchrun)' | head -n 3; exit 1; }
for f in train_sv.py sv_int8.py sv_enc.py scctc_h.py; do [ -f scripts/$f ] || { echo ABSENT $f; exit 1; }; done
[ -s model/SenseVoiceSmall/model.pt ] && [ -s diag_sylh/syl_vocab.json ] && [ -s diag_unc/full/sel/train_lam12_m2.csv ] && [ -s diag_jmlpl/extra_jml_pl.csv ] || { echo ENTREES_ABSENTES; exit 1; }
mkdir -p $O logs
sha256sum model/SenseVoiceSmall/model.pt diag_sylh/syl_vocab.json diag_unc/full/sel/train_lam12_m2.csv diag_jmlpl/extra_jml_pl.csv > $O/inputs_sha256.txt
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo DEBUT $(date -u +%H:%M:%S)
COMMON="--max-sec 90 --max-utt 30 --extra-labels diag_unc/full/sel/train_lam12_m2.csv --extra-csv diag_jmlpl/extra_jml_pl.csv --syl-taps 12,35,58 --syl-weight 0.15 --syl-vocab diag_sylh/syl_vocab.json --enc-lr 5e-5 --head-lr 5e-4 --syl-lr 5e-4 --seed 20261204"
torchrun --standalone --nproc_per_node 2 scripts/train_sv.py --out runs/sv_dry --steps 10 --freeze-steps 0 --warmup 5 --eval-every 10 --eval-limit 16 --log-every 5 --workers 4 $COMMON > logs/sv_dry.log 2>&1 || { echo DRY_KO; grep -v -i warn logs/sv_dry.log | tail -n 40; exit 1; }
grep -E 'etiquettes|clips externes|syllabes|train |controle|cles|parametres|batches|pas (1|5|10) |EVAL|ALIGN|EXEMPLE|FIN' logs/sv_dry.log | cut -c1-420
rm -rf runs/sv_dry; echo DRY_OK $(date -u +%H:%M:%S)
torchrun --standalone --nproc_per_node 2 scripts/train_sv.py --out $OUT --steps 500 --freeze-steps 100 --warmup 100 --eval-every 250 --log-every 50 --workers 6 $COMMON > logs/sv_trial.log 2>&1 || { echo TRIAL_KO; grep -v -i warn logs/sv_trial.log | tail -n 40; exit 1; }
grep -E 'train |pas |EVAL|ALIGN|EXEMPLE|meilleur|FIN' logs/sv_trial.log | cut -c1-420
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)
