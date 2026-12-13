#!/bin/bash
cd /workspace/zindi
cat scripts/cmp_align.py
echo =====
sed -n 60,135p scripts/sel_avg70_v.py
echo =====
grep -n -E 'lmU|noov|oovc|ctc|def |LN10|score\(' scripts/wnb_prepare.py | head -40
echo =====
python3 -I - <<'PY'
import pickle
D=pickle.load(open('diag_avgsc/sel_avgsc3h.pkl','rb'))
print(type(D).__name__, list(D.keys())[:10] if isinstance(D,dict) else len(D))
if isinstance(D,dict):
    for k,v in list(D.items())[:3]:
        print(k, type(v).__name__, (list(v.keys())[:12] if isinstance(v,dict) else (v[:2] if isinstance(v,list) else v)))
L=pickle.load(open('lm/val_logprobs_fwft4.pkl','rb'));print('fw4',len(L['items']),L['items'][0]['lp'].dtype,L['items'][0]['lp'].shape)
L=pickle.load(open('lm/val_logprobs_avgsc3h.pkl','rb'));print('a3h',len(L['items']),L['items'][0]['lp'].dtype,L['items'][0]['lp'].shape)
PY
df -h /workspace | tail -1; free -g | head -2
