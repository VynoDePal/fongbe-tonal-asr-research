# Copie du pkl de log-probabilites avec la penalite de blanc appliquee (blanc = indice 0), renormalise.
import sys,pickle
import numpy as np
src,dst,bp=sys.argv[1],sys.argv[2],float(sys.argv[3])
D=pickle.load(open(src,'rb'))
for x in D['items']:
    dt=x['lp'].dtype; lp=x['lp'].astype(np.float32); lp[:,0]-=bp
    m=lp.max(-1,keepdims=True); lp=lp-(m+np.log(np.exp(lp-m).sum(-1,keepdims=True)))
    x['lp']=lp.astype(dt)
D['blank_penalty']=bp
pickle.dump(D,open(dst,'wb'),protocol=4)
print('ECRIT',dst,bp,len(D['items']))
