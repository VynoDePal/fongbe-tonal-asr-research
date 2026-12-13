# Arret si le nouveau XLS-R est nettement moins bon que l'ancien comme verificateur (reglage A, IC95 entierement > 0).
import json,sys
d=json.load(open(sys.argv[1]))
b=d['A_e']['nouveau_vs_ancien']
print('A_nouveau_vs_ancien',json.dumps(b))
sys.exit(1 if b['ic95'][0]>0 else 0)
