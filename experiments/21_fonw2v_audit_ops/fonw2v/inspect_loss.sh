#!/bin/bash
ls -la /workspace/fonw2v_audit/ckpt; cat /workspace/fonw2v_audit/dl.log
PY=/workspace/omni-venv/bin/python
SP=$($PY -I -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
W=$SP/fairseq2/models/wav2vec2
echo =====CFG; sed -n 200,240p $W/config.py
echo =====LOSS; sed -n 165,340p $W/model.py
echo =====INTEROP; grep -n -E 'def |key|_map|r"' $W/interop.py | head -50
echo =====HUB; head -60 $W/hub.py | grep -n -E 'def |get_' 
