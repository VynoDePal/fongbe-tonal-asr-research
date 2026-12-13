set -u
cd /workspace/zindi
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python|/workspace/omni-venv/bin/python|bash scripts/run_llmsvd)' | grep -q . && { echo PROCESSUS_ACTIF; ps -eo args | grep -E '^(python|torchrun|bash scripts)' | head -n 5; exit 1; }
echo ===SHA_AVANT
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_AVANT_VERIFIES
T=$(ls -d runs/llmsvd runs/llmsvd_trial runs/llmsvd_long runs/llmsvd_long2 model/omniASR-LLM-300M-v2.pt system_llmsvd_int8_s2000 system_llmsvd_int8_final system_llmsvd2_int8_final 2>/dev/null)
echo CIBLES; for f in $T; do du -sh $f; done
for f in $T; do grep -q "$f" diag_omni/preserve_sha256.txt && { echo PROTEGE $f; exit 1; }; done
for f in $T; do n=$(basename $f); grep -l "$n" system_avgsc3h_full/*.json system_plavg30_full/*.json system_xlsr_selA3H/*.json 2>/dev/null | sed "s|^|REFERENCE_SYSTEME $n : |"; done
echo AVANT; df -h /workspace | tail -1
rm -rf -- $T && echo SUPPRIME
for f in $T; do [ -e $f ] && echo RESTE $f; done
echo ===SHA_APRES
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_APRES_VERIFIES
ls runs/avgsc3h/best.pt runs/plavg30 runs/xlsr_ext system_avgsc3h_full system_plavg30_full system_xlsr_selA3H > /dev/null && echo SOUMISSIONS_PRESENTES
echo CONSERVES; ls -d diag_llmsvd diag_llmsvd2 2>/dev/null; du -sh diag_llmsvd diag_llmsvd2 2>/dev/null
echo APRES; df -h /workspace | tail -1
echo ===RACINE; du -sh runs data model lm kd 2>/dev/null; echo SYSTEMES $(du -ch system_* demo_infer 2>/dev/null | tail -1 | cut -f1)
echo ===MODEL; du -sh model/* 2>/dev/null | sort -h
