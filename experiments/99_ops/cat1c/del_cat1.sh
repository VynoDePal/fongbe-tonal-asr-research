#!/bin/bash
# Suppression de la categorie 1 (demande utilisateur) : last.pt/state.pt de w2vsc, last.pt de w2vsc2, last.pt/state.pt de w2vsc3.
set -u
cd /workspace/zindi
pgrep -f 'python -I' > /dev/null && { echo PROCESSUS_ACTIF; exit 1; }
pgrep -f torchrun > /dev/null && { echo ENTRAINEMENT_ACTIF; exit 1; }
echo AVANT $(df -h /workspace | tail -n 1)
ITEMS="runs/w2vsc/last.pt runs/w2vsc/state.pt runs/w2vsc2/last.pt runs/w2vsc3/last.pt runs/w2vsc3/state.pt"
for d in w2vsc w2vsc2 w2vsc3; do [ -s runs/$d/best.pt ] || { echo BEST_ABSENT $d; exit 1; }; done
[ -s runs/w2vsc2/state.pt ] || { echo ETAT_W2VSC2_ABSENT; exit 1; }
for p in $ITEMS; do grep -qF "$p" diag_omni/preserve_sha256.txt && { echo PROTEGE $p; exit 1; }; done
echo CONTROLES_OK
for p in $ITEMS; do
  if [ -e "$p" ]; then s=$(du -sh "$p" | cut -f1); rm -f -- "$p"; echo SUPPRIME $s $p; else echo ABSENT $p; fi
done
echo APRES $(df -h /workspace | tail -n 1)
for d in w2vsc w2vsc2 w2vsc3; do echo $d: $(ls runs/$d | tr '\n' ' '); done
sha256sum -c diag_w2vsc3/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_VERIFIES
echo FIN
