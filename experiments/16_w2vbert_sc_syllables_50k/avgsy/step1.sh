set -u
cd /workspace/zindi
ps aux | grep -q '[t]rain_w2vbert' && { echo ENTRAINEMENT_ACTIF; exit 1; }
python3 -I - <<'EOF'
import torch, sys
a = torch.load('runs/w2vsy2/best.pt', map_location='cpu', weights_only=False)
b = torch.load('runs/w2vsy2/last.pt', map_location='cpu', weights_only=False)
ma, mb = a['model'], b['model']
ok = ma.keys() == mb.keys() and all(torch.equal(ma[k], mb[k]) for k in ma) and a['step'] == b['step'] and a['vocab'] == b['vocab']
print('EGAUX', ok, a['step'], b['step'], len(ma))
sys.exit(0 if ok else 1)
EOF
[ $? -eq 0 ] || { echo NON_EGAUX; exit 1; }
rm runs/w2vsy2/last.pt && echo LAST_SUPPRIME
df -h /workspace | tail -1
python3 -I - <<'EOF'
import torch
A = torch.load('runs/avgsc3h/best.pt', map_location='cpu', weights_only=False)
B = torch.load('runs/w2vsy2/best.pt', map_location='cpu', weights_only=False)
for n, c in (('a3h', A), ('sy2', B)):
    cf = c['config']
    print(n, 'kind', c.get('kind'), 'step', c.get('step'), 'avg', c.get('avg'))
    print(n, 'config', {k: cf.get(k) for k in cf if any(s in k for s in ('sc_', 'syl', 'tap', 'cond', 'vocab_size', 'num_hidden_layers'))})
    print(n, 'args', {k: v for k, v in (c.get('args') or {}).items() if any(s in k for s in ('sc_', 'syl'))})
KA, KB = set(A['model']), set(B['model'])
print('cles a3h', len(KA), 'sy2', len(KB), 'communes', len(KA & KB))
print('seulement a3h', sorted(KA - KB)[:20])
print('seulement sy2', sorted(KB - KA)[:20])
print('vocab egal', A['vocab'] == B['vocab'])
bad = [k for k in KA & KB if A['model'][k].shape != B['model'][k].shape]
print('formes differentes', bad[:10])
print('cles sc', sorted(k for k in KA if 'sc' in k.split('.')[0] or k.startswith('sc'))[:20])
EOF
echo ===DUMP
head -n 12 scripts/dump_val_logprobs_sch.py | cut -c1-250
ls scripts | grep -E 'dump_val_logprobs'
ls -la lm/val_logprobs_avgsc3h.pkl lm/val_logprobs_w2vsy2.pkl
