set -u
cd /workspace/zindi
ps aux | grep -E '[t]rain_|[d]ump_val|[w]nb_prepare|[s]el_avg70|[e]val_lm_boot|[t]ranscribe' && { echo PROCESSUS_ACTIF; exit 1; }
T='runs/omA runs/omB runs/omC runs/w2vsc4b runs/w2vsc4a runs/avgsc4b runs/dpo_C runs/dpo_D runs/rnnt_A runs/rnnt_B'
echo CIBLES; for d in $T; do [ -d $d ] || { echo ABSENT $d; exit 1; }; du -sh $d; done
for d in $T; do grep -q "$d/" diag_omni/preserve_sha256.txt && { echo PROTEGE $d; exit 1; }; done
for d in $T; do n=$(basename $d); grep -rl --include=*.sh --include=*.json --include=*.txt "runs/$n/" system_avgsc3h_full system_plavg30_full 2>/dev/null | head -n 3 | sed "s|^|REFERENCE_SYSTEME $n : |"; done
echo AVANT; df -h /workspace | tail -1
rm -rf $T && echo SUPPRIME
for d in $T; do [ -e $d ] && echo RESTE $d; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_VERIFIES
ls runs/avgsc3h/best.pt runs/plavg30 runs/xlsr_ext system_avgsc3h_full system_plavg30_full > /dev/null && echo SOUMISSIONS_PRESENTES
echo APRES; df -h /workspace | tail -1
echo ===RACINE; du -sh runs data model lm kd 2>/dev/null
