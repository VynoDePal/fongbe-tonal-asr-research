#!/bin/bash
cd /workspace/zindi
ls -la diag_fwft3/nb_fwft4.pkl diag_avgsc/nb_avgsc3h.pkl diag_wnb/nb_1000.pkl
head -30 scripts/oracle_nbest.py
echo =====
python3 -I - <<'PY'
import pickle
for f in ('diag_fwft3/nb_fwft4.pkl','diag_avgsc/nb_avgsc3h.pkl'):
    D=pickle.load(open(f,'rb')); print(f,type(D).__name__,list(D.keys()) if isinstance(D,dict) else '')
    it=D['items']; x=it[0]; print(' n',len(it),'cles',list(x.keys()))
    h=x['hyps']; print(' nhyps',len(h),'cles_hyp',list(h[0].keys()))
    print(' rangs',[(y.get('rank32'),y.get('rank64')) for y in h[:20]])
PY
df -h /workspace | tail -1
