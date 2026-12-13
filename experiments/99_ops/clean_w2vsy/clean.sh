set -u
cd /workspace/zindi
ps aux | grep -E '[t]rain_w2vbert|[a]vg_sy2_dump|[w]nb_prepare|[s]el_avg70_v|[e]val_lm_boot' && { echo PROCESSUS_ACTIF; exit 1; }
T=$(ls -d runs/w2vsy runs/w2vsy2/state.pt lm/val_logprobs_avgsy_*.pkl diag_avgsy/nb_*.pkl 2>/dev/null)
echo CIBLES; for f in $T; do du -sh $f; done
for f in $T; do grep -q "$f" diag_omni/preserve_sha256.txt && { echo PROTEGE $f; exit 1; }; done
grep -q 'runs/w2vsy/' diag_omni/preserve_sha256.txt && { echo PROTEGE_DOSSIER; exit 1; }
echo AVANT; df -h /workspace | tail -1
rm -rf runs/w2vsy && rm -f runs/w2vsy2/state.pt lm/val_logprobs_avgsy_*.pkl diag_avgsy/nb_*.pkl && echo SUPPRIME
ls runs/w2vsy2 diag_avgsy; ls lm | grep avgsy || echo AUCUN_AVGSY_LM
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_PROTEGES_VERIFIES
echo APRES; df -h /workspace | tail -1
echo ===RUNS; du -sh runs/* 2>/dev/null | sort -h
echo ===RACINE; du -sh /workspace/zindi/* /root/.cache 2>/dev/null | sort -h | tail -n 15
echo ===LM_GROS; du -sh lm/* 2>/dev/null | sort -h | tail -n 12
echo ===DIAG_GROS; du -sh diag_* 2>/dev/null | sort -h | tail -n 12
