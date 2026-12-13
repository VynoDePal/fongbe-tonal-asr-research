import json, glob, os, sys
os.chdir('/workspace/zindi')
pats = ['diag_*/cmp_*.json', 'diag_*/eval_*.json', 'diag_*/greedy*.json', 'diag_*/compare_*.json', 'diag_*/oracle*.json', 'diag_*/tone_oracle.json', 'diag_tone05/*.json', 'diag_rnnt/*.json', 'diag_mbr*/*.json', 'diag_jmlpl/overlap.json', 'diag_fwu*/sel*.json', 'diag_fwu5/*.json', 'diag_unc/eval*.json', 'diag_unc/cmp*.json', 'diag_ens/rerank_avg70.json', 'logs/frugal_*.json', 'diag_*/frugal*.json']
KEEP = ('composite', 'delta', 'ic95', 'p_aucun_gain', 'RTF', 'size_bytes', 'peak_memory_bytes', 'alpha', 'beta', 'seuil', 'thr', 'frac', 'part', 'oracle', 'pct', 'acc', 'auc', 'n_')
def walk(o, p, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ('grille_test', 'grille', 'grid', 'threads', 'command', 'size_detail', 'notes', 'per_clip', 'clips_list'):
                continue
            walk(v, p + [str(k)], out)
    elif isinstance(o, list):
        if len(o) <= 3 and all(isinstance(x, (int, float)) for x in o):
            out.append(('.'.join(p), o))
    else:
        last = p[-1] if p else ''
        if 'reglage' in p and last == 'composite':
            return
        if any(last.startswith(k) or last == k for k in KEEP) or (p and p[-2:-1] == ['score']):
            if isinstance(o, float):
                o = round(o, 5)
            out.append(('.'.join(p), o))
seen = set()
files = []
for pat in pats:
    for f in sorted(glob.glob(pat)):
        if f not in seen and os.path.getsize(f) < 60000:
            seen.add(f); files.append(f)
files.sort(key=lambda f: os.path.getmtime(f))
for f in files:
    try:
        d = json.load(open(f))
    except Exception as e:
        print('##', f, 'ERR', e); continue
    out = []
    walk(d, [], out)
    out = out[:40]
    import time
    print('##', time.strftime('%m-%d', time.localtime(os.path.getmtime(f))), f)
    print('  ' + ' | '.join(k + '=' + json.dumps(v) for k, v in out))
