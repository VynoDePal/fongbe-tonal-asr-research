set -u
cd /workspace/zindi
ps aux | grep -q '[t]rain_w2vbert' && { echo ENTRAINEMENT_ACTIF; exit 1; }
test ! -e logs/run_w2vsy2.log || { echo LOG_PRESENT; exit 1; }
test ! -e runs/w2vsy2 || { echo RUN_PRESENT; exit 1; }
python3 -I - <<'EOF'
import torch, sys
a = torch.load('runs/w2vsy/best.pt', map_location='cpu', weights_only=False)
b = torch.load('runs/w2vsy/last.pt', map_location='cpu', weights_only=False)
ma, mb = a['model'], b['model']
ok = ma.keys() == mb.keys() and all(torch.equal(ma[k], mb[k]) for k in ma) and a['step'] == b['step'] and a['vocab'] == b['vocab']
print('EGAUX', ok, a['step'], b['step'], len(ma))
sys.exit(0 if ok else 1)
EOF
[ $? -eq 0 ] || { echo NON_EGAUX; exit 1; }
rm runs/w2vsy/last.pt && echo LAST_SUPPRIME
python3 -I - <<'EOF'
import os
p = 'scripts/run_w2vsy2.sh'; t = open(p).read(); s = '[ "$F" -ge 12 ]'
assert t.count(s) == 1
open(p + '.tmp', 'w').write(t.replace(s, '[ "$F" -ge 11 ]')); os.replace(p + '.tmp', p); print('SEUIL_11')
EOF
bash -n scripts/run_w2vsy2.sh || { echo SYNTAXE_KO; exit 1; }
df -h /workspace | tail -1
setsid nohup bash scripts/run_w2vsy2.sh > logs/run_w2vsy2.log 2>&1 < /dev/null &
sleep 5; echo LANCE; cat logs/run_w2vsy2.log
