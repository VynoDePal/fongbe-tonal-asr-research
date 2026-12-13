# Choisit le meilleur point de depart entre A (W2V 300M) et B (CTC 300M v2) selon le meilleur critere glouton. Affiche le chemin d'init.
import json
def best(r):
    v=[json.loads(l) for l in open('/workspace/zindi/runs/%s/metrics.jsonl'%r)]
    return min(d['general']['score']+0.5*d['religious']['score'] for d in v)
a=best('omA'); b=best('omB')
print('model/omniASR-W2V-300M.pt' if a<=b else 'model/omniASR-CTC-300M-v2.pt', 'A' if a<=b else 'B', '%.4f'%a, '%.4f'%b)
