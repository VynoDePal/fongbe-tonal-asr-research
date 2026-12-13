# Controle de l'essai court : etat w2vsc2 charge, 4 cles nouvelles, groupe syllabes, score glouton plausible, perte syllabique finie.
import re,sys
t=open(sys.argv[1],encoding='utf-8',errors='replace').read()
m=re.findall(r"EVAL pas 10 general \{'score': ([0-9.]+)",t)
s=re.findall(r" syl ([0-9.]+) ",t)
ok=('init etat runs/w2vsc2/state.pt' in t and 'cles nouvelles 4' in t and 'groupe syllabes' in t and bool(m) and float(m[0])<0.4 and bool(s) and all(float(v)<1e6 for v in s))
print('CONTROLE_DRY score',m,'perte_syl',s,'OK' if ok else 'ECHEC',flush=True); sys.exit(0 if ok else 1)
