# Comparaison a pas egal : SenseVoiceSmall SC + syllabes (runs/sv) contre les autres modeles entraines depuis leur modele de base.
# Critere = general + 0.5 x religieux (glouton, plus bas = meilleur). Metriques lues dans metrics.jsonl ou, a defaut, dans les journaux. Lecture seule.
import json, os, re, ast, sys
Z = '/workspace/zindi'
RUNS = [('sv', 'SenseVoice SC+syl', 'runs/sv/metrics.jsonl'), ('w2vsc', 'w2v-BERT SC-CTC', 'runs/w2vsc/metrics.jsonl'),
        ('w2vsy', 'w2v-BERT SC+syl', 'logs/w2vsy.log'), ('w2v', 'w2v-BERT CTC', 'runs/w2v/metrics.jsonl'),
        ('xlsr', 'XLS-R 300M', 'runs/xlsr/metrics.jsonl'), ('c1b', 'CTC 1B', 'runs/c1b/metrics.jsonl'),
        ('whisper', 'Whisper med.', 'runs/whisper/metrics.jsonl'), ('b1', 'Omni 300M B1', 'runs/b1/metrics.jsonl')]
RX = re.compile(r"EVAL pas (\d+) general (\{[^}]*\}) religieux (\{[^}]*\})")
def load(p):
    out = {}; f = os.path.join(Z, p)
    if not os.path.exists(f): return out
    for l in open(f, encoding='utf-8', errors='replace'):
        try:
            if p.endswith('.jsonl'):
                d = json.loads(l); s = int(d['step']); g = d['general']['score']; r = d['religious']['score']
            else:
                m = RX.search(l)
                if not m: continue
                s = int(m.group(1)); g = ast.literal_eval(m.group(2))['score']; r = ast.literal_eval(m.group(3))['score']
            out[s] = (g, r, g + 0.5 * r)
        except Exception:
            continue
    return out
D = {k: load(p) for k, _, p in RUNS}; N = {k: n for k, n, _ in RUNS}
steps = sorted(D['sv'])
if '--last' in sys.argv: steps = steps[-2:]
for s in steps:
    vals = sorted((D[k][s][2], k) for k in D if s in D[k])
    rk = [k for _, k in vals].index('sv') + 1
    print('PAS %d | %s | rang %d/%d' % (s, ' | '.join('%s %.4f' % (N[k], c) for c, k in vals), rk, len(vals)))
    x = D['sv'][s]
    for ref in ('w2vsc', 'xlsr'):
        w = D[ref].get(s)
        if w: print('   SenseVoice general %.4f religieux %.4f | %s general %.4f religieux %.4f | ecart critere %+.4f' % (x[0], x[1], N[ref], w[0], w[1], x[2] - w[2]))
for k, n, _ in RUNS:
    if D[k]:
        b = min(D[k].items(), key=lambda kv: kv[1][2]); print('MEILLEUR %s %.4f au pas %d (pas max %d)' % (n, b[1][2], b[0], max(D[k])))
