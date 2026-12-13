set -u
cd /workspace/zindi
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | head -n 3; exit 1; }
T='model/omniASR-LLM-300M-v2.pt model/omniASR-W2V-300M.pt model/omniASR-CTC-300M-v2.pt'
echo CIBLES; for f in $T; do [ -e $f ] || { echo ABSENT $f; exit 1; }; du -sh $f; done
for f in $T; do grep -q "$f" diag_omni/preserve_sha256.txt && { echo PROTEGE $f; exit 1; }; done
for f in $T; do n=$(basename $f); grep -l "$n" system_avgsc3h_full/*.json system_plavg30_full/*.json system_xlsr_selA3H/*.json 2>/dev/null | sed "s|^|REFERENCE_SYSTEME $n : |"; done
echo AVANT; df -h /workspace | tail -1
rm -f -- $T && echo SUPPRIME
for f in $T; do [ -e $f ] && echo RESTE $f; done
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_VERIFIES
ls runs/avgsc3h/best.pt runs/plavg30 runs/xlsr_ext system_avgsc3h_full system_plavg30_full system_xlsr_selA3H > /dev/null && echo SOUMISSIONS_PRESENTES
echo APRES; df -h /workspace | tail -1
echo ===RACINE; du -sh runs data model lm kd 2>/dev/null; echo SYSTEMES $(du -ch system_* demo_infer 2>/dev/null | tail -1 | cut -f1); echo DIAG $(du -ch diag_* 2>/dev/null | tail -1 | cut -f1)
echo ===MODEL; du -sh model/* 2>/dev/null | sort -h
echo ===RUNS_GROS; du -sh runs/* 2>/dev/null | sort -h | tail -n 6
