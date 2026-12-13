set -u
cd /workspace/zindi
ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | grep -q . && { echo PROCESSUS_ACTIF; ps -eo args | grep -E '^(python|torchrun|/opt/conda/bin/python)' | head -n 3; exit 1; }
T=$(ls -d runs/sv runs/sv2 runs/sv_trial system_sv_int8 system_svfon_int8 system_svfon2_int8 lm/val_logprobs_svfon*.pkl model/SenseVoiceSmall 2>/dev/null)
echo CIBLES; for f in $T; do du -sh $f; done
for f in $T; do grep -q "$f" diag_omni/preserve_sha256.txt && { echo PROTEGE $f; exit 1; }; done
for f in $T; do n=$(basename $f); grep -rl "$n" system_avgsc3h_full system_plavg30_full system_xlsr_selA3H 2>/dev/null | head -n 2 | sed "s|^|REFERENCE_SYSTEME $n : |"; done
echo AVANT; df -h /workspace | tail -1
rm -rf -- $T && echo SUPPRIME
for f in $T; do [ -e $f ] && echo RESTE $f; done
ls lm | grep svfon || echo AUCUN_SVFON_LM
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_VERIFIES
ls runs/avgsc3h/best.pt runs/plavg30 runs/xlsr_ext system_avgsc3h_full system_plavg30_full system_xlsr_selA3H > /dev/null && echo SOUMISSIONS_PRESENTES
echo APRES; df -h /workspace | tail -1
echo ===RACINE; du -sh runs data model lm kd 2>/dev/null; du -sh system_* demo_infer 2>/dev/null | sort -h
echo ===RUNS; du -sh runs/* 2>/dev/null | sort -h
echo ===MODEL; du -sh model/* 2>/dev/null | sort -h
echo ===LM_GROS; du -sh lm/* 2>/dev/null | sort -h | tail -n 8; echo LM_PKL $(ls lm/*.pkl 2>/dev/null | wc -l) fichiers $(du -ch lm/*.pkl 2>/dev/null | tail -1 | cut -f1)
echo ===DIAG_GROS; du -sh diag_* 2>/dev/null | sort -h | tail -n 8
echo ===HF; du -sh /root/.cache/huggingface 2>/dev/null; ls /root/.cache/huggingface
