#!/bin/bash
# Environnement separe pour le professeur omniASR LLM 300M v2 (ne touche pas au torch du CTC).
set -uo pipefail
cd /workspace
apt-get install -y -q libsndfile1 > /dev/null 2>&1 || true
python -m venv /workspace/omni-venv
source /workspace/omni-venv/bin/activate
pip install -q --upgrade pip
pip install -q omnilingual-asr 2>&1 | tail -5
python -c "import torch,fairseq2;print("torch",torch.__version__,"fairseq2",fairseq2.__version__,"cuda",torch.cuda.is_available())"
pip show omnilingual-asr | grep -e Version -e Location
echo FIN_PIP
mkdir -p /workspace/zindi/model
cd /workspace/zindi/model && wget -q -c https://dl.fbaipublicfiles.com/mms/omniASR-LLM-300M-v2.pt && ls -la omniASR-LLM-300M-v2.pt && sha256sum omniASR-LLM-300M-v2.pt
echo FIN_DL
