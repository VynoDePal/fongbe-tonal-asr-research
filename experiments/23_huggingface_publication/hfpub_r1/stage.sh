#!/bin/bash
# Preparation des depots Hugging Face (lecture seule des systemes et checkpoints existants, liens physiques pour les gros fichiers INT8).
set -u
export PYTHONDONTWRITEBYTECODE=1
cd /workspace/zindi || exit 1
H=/workspace/hfpub; R=/workspace/fonw2v/hfpub_r1
A=$H/fongbe-tonal-asr-union; B=$H/fongbe-w2v-bert-2.0-sc-ctc; C=$H/fonw2v-300m
[ -e $H ] && { echo DOSSIER_PRESENT; exit 1; }
ps -eo args | grep -E '[t]orchrun|[i]nfer_union|[m]easure_frugality' && { echo PROCESSUS_ACTIF; exit 1; }
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ $F -ge 6 ] || { echo DISQUE_INSUFFISANT; exit 1; }
for f in system_w2vclean_full/model_int8.pt system_w2vclean_full/lm.bin system_fwu_wcl/model_int8.pt system_fwu_wcl/sel.json runs/w2vclean/best.pt runs/fwft4/best.pt /workspace/fonw2v/runs/stage3/ckpt_step005000/state.pt logs/fwu3_smoke_in.csv logs/fwu3_smoke_out.csv model/w2v-bert-2.0/preprocessor_config.json; do [ -s $f ] || { echo ABSENT $f; exit 1; }; done
mkdir -p $A/w2vclean $A/fonw2v $A/src $B/src $C/ssl $C/ctc $C/src
for f in preprocessor_config.json vocab.json lm.json unigrams.txt; do cp system_w2vclean_full/$f $A/w2vclean/; done
ln system_w2vclean_full/model_int8.pt $A/w2vclean/model_int8.pt
ln system_w2vclean_full/lm.bin $A/w2vclean/lm.bin
ln system_fwu_wcl/model_int8.pt $A/fonw2v/model_int8.pt
cp system_fwu_wcl/vocab.json $A/fonw2v/
for f in infer_union.py infer_w2v_sc.py scctc.py fw_int8.py omni_sc.py ctc_model.py; do cp scripts/$f $A/src/; done
cp scripts/scctc.py $B/src/; cp scripts/omni_sc.py scripts/ctc_model.py $C/src/
cp $R/transcribe.py $A/
cp model/w2v-bert-2.0/preprocessor_config.json $B/
python3 -I $R/rewrite.py || exit 1
grep -rn /workspace $A/src $A/transcribe.py | grep -v omni_sc.py && echo CHEMINS_RESTANTS
echo DEBUT_CONVERSION $(date -u +%H:%M:%S)
python3 -I $R/convert.py 2>&1 | grep -v -i warn || { echo CONVERSION_KO; exit 1; }
ls $C/ssl/model.safetensors > /dev/null || { echo CONVERSION_KO; exit 1; }
echo == VERIFICATION $(date -u +%H:%M:%S)
FILES=$(tail -n +2 logs/fwu3_smoke_in.csv | cut -d, -f2 | sed 's#^#/workspace/zindi/data/#' | tr '\n' ' ')
(cd $A && python3 -I transcribe.py $FILES --output /tmp/hf_verif.csv) > logs/hfpub_verif.log 2>&1 || { echo VERIF_KO; grep -vi warn logs/hfpub_verif.log | tail -n 20; exit 1; }
python3 -I $R/compare_verif.py logs/fwu3_smoke_out.csv /tmp/hf_verif.csv
find $H -name __pycache__ -prune -exec rm -rf {} \;
echo == LICENCES
grep -i -m3 -E 'license' model/w2v-bert-2.0/README.md
for d in /workspace/omni-venv/lib/python3*/site-packages/omnilingual_asr*.dist-info /workspace/omni-venv/lib/python3*/site-packages/fairseq2-*.dist-info; do echo $(basename $d) $(grep -i -E '^(License|Classifier: License)' $d/METADATA | head -2 | tr '\n' ' '); done
grep -r -h -i -B2 -A8 'omniASR_W2V_300M' /workspace/omni-venv/lib/python3*/site-packages/omnilingual_asr 2>/dev/null | grep -i -E 'name:|license|checkpoint' | head -8
echo == VOCAB; cat $B/vocab.json; echo
echo == TAILLES; du -sh $A $B $C
find $H -type f -printf '%s %p\n' | sort -k2
df -h /workspace | tail -1
echo FIN_TOUT $(date -u +%H:%M:%S)
