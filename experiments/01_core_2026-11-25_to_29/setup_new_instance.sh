#!/bin/bash
# Environnement de la nouvelle instance : bibliotheques Python et KenLM.
cd /workspace
apt-get update -q > /dev/null 2>&1; apt-get install -y -q build-essential cmake libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev zlib1g-dev libbz2-dev liblzma-dev libsndfile1 > /dev/null 2>&1
pip install -q pyctcdecode https://github.com/kpu/kenlm/archive/master.zip rapidfuzz soundfile sentencepiece bitsandbytes "numpy<2" 2>&1 | tail -3
python -c "import pyctcdecode,kenlm,rapidfuzz,soundfile,sentencepiece,bitsandbytes;print(chr(108)+chr(105)+chr(98)+chr(115),chr(111)+chr(107))"
mkdir -p /workspace/zindi/kenlm && cd /workspace/zindi/kenlm && wget -q -O kenlm.tar.gz https://github.com/kpu/kenlm/archive/master.tar.gz && tar xzf kenlm.tar.gz --strip-components=1 && mkdir -p build && cd build && cmake .. -DKENLM_MAX_ORDER=6 > /dev/null 2>&1 && make -j 12 lmplz build_binary > /dev/null 2>&1; ls -la /workspace/zindi/kenlm/build/bin
mkdir -p /workspace/zindi/model && cd /workspace/zindi/model && wget -q -c https://dl.fbaipublicfiles.com/mms/omniASR-CTC-300M-v2.pt && ls -la
echo FIN_SETUP
