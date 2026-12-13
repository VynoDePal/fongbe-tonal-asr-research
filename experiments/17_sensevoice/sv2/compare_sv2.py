# Comparaison a pas egal des prolongements : SenseVoice prolonge (runs/sv2) contre w2vsy2 et w2vsc2 (prolongements a taux bas).
# Critere = general + 0.5 x religieux (glouton, plus bas = meilleur). Lecture seule.
import json, os, sys
Z = '/workspace/zindi'
RUNS = [('sv2', 'SenseVoice prolonge', 'runs/sv2/metrics.jsonl'), ('w2vsy2', 'w2v-BERT SC+syl prolonge', 'runs/w2vsy2/metrics.jsonl'),
        ('w2vsc2', 'w2v-BERT SC-CTC prolonge', 'runs/w2vsc2/metrics.jsonl')]
def load(p):
    out = {}; f = os.path.join(Z, p)
    if not os.path.exists(f): return out
    for l in open(f):
        try:
            d = json.loads(l); g = d['general']['score']; r = d['religious']['score']; out[int(d['step'])] = (g, r, g + 0.5 * r)
        except Exception:
            continue
    return out
D = {k: load(p) for k, _, p in RUNS}; N = {k: n for k, n, _ in RUNS}
base = load('runs/sv/metrics.jsonl')
if base:
    b = min(base.items(), key=lambda kv: kv[1][2]); print('DEPART SenseVoice runs/sv meilleur %.4f au pas %d' % (b[1][2], b[0]))
steps = sorted(D['sv2'])
if '--last' in sys.argv: steps = steps[-2:]
for s in steps:
    vals = sorted((D[k][s][2], k) for k in D if s in D[k])
    x = D['sv2'][s]
    print('PAS %d | %s | SenseVoice general %.4f religieux %.4f' % (s, ' | '.join('%s %.4f' % (N[k], c) for c, k in vals), x[0], x[1]))
for k, n, _ in RUNS:
    if D[k]:
        b = min(D[k].items(), key=lambda kv: kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)' % (n, b[1][2], b[0], max(D[k])))
