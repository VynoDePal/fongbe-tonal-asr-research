#!/bin/bash
# Suppression de la categorie 1 (demande utilisateur), avec controles prealables.
set -u
Z=/workspace/zindi; J=/workspace/ext/jml
cd $Z
pgrep -f python > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
echo AVANT $(df -h /workspace | tail -n 1)
ITEMS="$Z/runs/w2vjml/last.pt $Z/runs/w2vjml_ext/last.pt $Z/runs/w2vpl/last.pt $Z/runs/xlsrjml/last.pt $J/tar0 $J/tar67 $J/x0 $Z/diag_jmlpl/lp $Z/diag_jmlpl/lp_c1b $Z/lm/layers_train_b1u.pkl $Z/lm/layers_train_kd.pkl $Z/lm/layers_val_b1u.pkl $Z/lm/layers_val_kd.pkl $Z/lm/val_logprobs_plavg50.pkl $Z/lm/val_logprobs_plavg70.pkl $Z/lm/val_logprobs_xlsrjml_int8.pkl.part"
for d in w2vjml w2vjml_ext w2vpl xlsrjml; do [ -s runs/$d/best.pt ] || { echo BEST_ABSENT $d; exit 1; }; done
[ -s diag_jmlpl/sel/sel_all.pkl ] || { echo SEL_ABSENT; exit 1; }
[ -s lm/val_logprobs_xlsrjml_int8.pkl ] || { echo LP_XLSRJML_ABSENT; exit 1; }
[ -d $J/x67 ] && [ -d $J/xu ] || { echo EXTRAITS_ABSENTS; exit 1; }
for f in diag_jml/jml_extra.csv diag_jmlpl/extra_jml_pl.csv; do grep -q '/x0/' $f && { echo X0_REFERENCE $f; exit 1; }; done
for p in $ITEMS; do r=$(echo "$p" | sed "s#^$Z/##"); grep -qF "$r" diag_omni/preserve_sha256.txt && { echo PROTEGE $r; exit 1; }; done
echo CONTROLES_OK
for p in $ITEMS; do
  if [ -e "$p" ]; then s=$(du -sh "$p" | cut -f1); rm -rf -- "$p"; echo SUPPRIME $s $p; else echo ABSENT $p; fi
done
echo APRES $(df -h /workspace | tail -n 1)
for d in w2vjml w2vjml_ext w2vpl xlsrjml; do ls -la runs/$d/best.pt | awk '{print $5, $9}'; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_VERIFIES
echo FIN
