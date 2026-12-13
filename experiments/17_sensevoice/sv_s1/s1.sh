set -u
cd /workspace/zindi
for d in model/SenseVoiceSmall model/sensevoice_src logs/sv_download.log; do [ -e $d ] && { echo DEJA_PRESENT $d; exit 1; }; done
ps aux | grep -E '[t]rain_|[i]nfer_|[m]easure_frugality' && { echo PROCESSUS_ACTIF; exit 1; }
mkdir -p model/SenseVoiceSmall model/sensevoice_src logs
setsid nohup python3 -I -c "from huggingface_hub import snapshot_download as s; p=s('FunAudioLLM/SenseVoiceSmall', local_dir='/workspace/zindi/model/SenseVoiceSmall'); print('TELECHARGE', p)" > logs/sv_download.log 2>&1 < /dev/null &
curl -sSfL -o model/sensevoice_src/model.py https://raw.githubusercontent.com/FunAudioLLM/SenseVoice/main/model.py && echo SRC_OK
wc -l model/sensevoice_src/model.py; sha256sum model/sensevoice_src/model.py
grep -n -E '^class |^def |    def |^import|^from' model/sensevoice_src/model.py | head -n 90
python3 -I -c "import torchaudio;print('torchaudio',torchaudio.__version__)" 2>&1 | tail -n 1
echo ===XLSR; wc -l scripts/xlsr_int8.py; sed -n 1,80p scripts/xlsr_int8.py
echo ===W; grep -n -E '^def |^import|^from' scripts/infer_w2v_sc.py
echo ===SELX; sed -n 60,92p scripts/infer_selx_sc.py
echo ===SELJSON; cat system_xlsr_selA3H/sel.json; ls -la system_xlsr_selA3H
sleep 20; cat logs/sv_download.log | tail -n 3; du -sh model/SenseVoiceSmall; df -h /workspace | tail -1
