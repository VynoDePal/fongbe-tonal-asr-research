#!/bin/bash
# Suppression de la categorie 1 (experiences closes). Refuse si un calcul tourne ou si un chemin vise contient un fichier protege.
cd /workspace/zindi || exit 1
N=$(pgrep -fc 'python -I scripts|torchrun')
[ "$N" = 0 ] || { echo CALCUL_EN_COURS $N; exit 1; }
T="runs/w2v_mwer2k runs/w2v_ctcc2k runs/mwer3 runs/mwer3_ctrl runs/mwavg70 runs/mwavg50 runs/ctavg50 runs/w2vavg50 runs/w2vavg30 runs/joint_A runs/joint_B runs/joint_C runs/aed_A runs/aed_B runs/aed_dry_A runs/aed_dry_B runs/jdry_A runs/jdry_B runs/jdry_C runs/w2v_otc_smoke runs/w2v_cr_smoke runs/whisper_smoke diag_probe diag_joint diag_aed diag_tone diag_layers_omni diag_unc/avg70"
P=$(cat diag_omni/preserve_sha256.txt logs/mwer3_preserve_sha256.txt diag_wnb/whisper_best_sha.txt | awk '{print $2}')
for t in $T; do for p in $P; do case "$p" in "$t"/*|"$t") echo PROTEGE $p dans $t; exit 1;; esac; done; done
echo AVANT $(df -h /workspace | tail -1)
for t in $T; do if [ -e "$t" ]; then s=$(du -sb "$t" | cut -f1); rm -rf -- "$t" && echo SUPPRIME $t $(awk -v s=$s 'BEGIN{printf "%.2f Go", s/1e9}'); else echo ABSENT $t; fi; done
echo APRES $(df -h /workspace | tail -1)
echo VERIF_EMPREINTES
sha256sum -c diag_omni/preserve_sha256.txt logs/mwer3_preserve_sha256.txt diag_wnb/whisper_best_sha.txt 2>&1 | grep -vc ': OK$' | sed 's/^/non_ok=/'
sha256sum -c diag_omni/preserve_sha256.txt logs/mwer3_preserve_sha256.txt diag_wnb/whisper_best_sha.txt 2>&1 | grep -c ': OK$' | sed 's/^/ok=/'
echo FIN_NETTOYAGE
