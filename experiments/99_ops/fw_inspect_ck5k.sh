#!/bin/bash
cd /tmp
python3 -I - <<'PYEOF'
import torch
ck=torch.load('/workspace/fonw2v/runs/stage3/ckpt_step005000/state.pt',map_location='cpu',weights_only=False)
print('TOP',type(ck).__name__,list(ck.keys())[:20] if isinstance(ck,dict) else '')
sd=ck['model'] if isinstance(ck,dict) and 'model' in ck else ck
ks=list(sd.keys())
print('NKEYS',len(ks))
print('SAMPLE',ks[:6])
print('WRAP',sum('_checkpoint_wrapped_module.' in k for k in ks))
print('POS',[k for k in ks if 'pos_encoder' in k])
print('DTYPE',sd[ks[0]].dtype)
PYEOF
echo =====
head -60 /workspace/zindi/scripts/compare_omni.py
echo =====
head -20 /workspace/zindi/scripts/choose_omni.py
echo =====
ls /workspace/zindi/runs/omA /workspace/zindi/runs/omB /workspace/zindi/runs/omC 2>&1 | head
