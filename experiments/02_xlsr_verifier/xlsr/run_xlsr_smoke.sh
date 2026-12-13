#!/bin/bash
# Telechargement de facebook/wav2vec2-xls-r-300m (pre-entrainement seul, sans affinage) puis essai de 60 pas.
cd /workspace/zindi
export PYTHONUNBUFFERED=1
if [ ! -f model/xls-r-300m/config.json ]; then
  python -I -c "from huggingface_hub import snapshot_download as s; print(s('facebook/wav2vec2-xls-r-300m',local_dir='/workspace/zindi/model/xls-r-300m',allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin','*.safetensors']))" > logs/xlsr_download.log 2>&1 || { echo DL_KO; exit 1; }
fi
ls -la model/xls-r-300m
echo FIN_DL
test -e runs/xlsr_smoke && { echo SMOKE_EXISTE; exit 1; }
torchrun --standalone --nproc_per_node 2 scripts/train_xlsr.py --out runs/xlsr_smoke --steps 60 --eval-every 60 --eval-limit 100 --log-every 10 --freeze-steps 20 --warmup 30 > logs/xlsr_smoke.log 2>&1 || { echo SMOKE_KO; exit 1; }
echo FIN_SMOKE
