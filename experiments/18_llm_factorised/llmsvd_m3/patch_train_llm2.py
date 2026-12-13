# Cree scripts/train_llmsvd_long2.py depuis train_llmsvd_long.py : --init-state charge modele + optimiseur d'un state.pt
# (prolongement de runs/llmsvd_long) sans reprendre ses compteurs. Refuse d'ecraser un fichier existant.
import os, sys
NL=chr(10)
src='scripts/train_llmsvd_long.py'; dst='scripts/train_llmsvd_long2.py'
if os.path.exists(dst) or os.path.exists(dst+'.tmp'): sys.exit('DEJA_PRESENT')
t=open(src,encoding='utf-8').read()
a="ap.add_argument('--resume',action='store_true')"
b=a+"; ap.add_argument('--init-state',default='')"
c="opt=bnb.optim.AdamW8bit([{'params':ENCP,'lr':0.0},{'params':DECP,'lr':0.0},{'params':NEW,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)"
d=c+NL+"if a.init_state and not (a.resume and os.path.exists(a.out+'/state.pt')):"+NL+"    _st=torch.load(a.init_state,map_location='cpu',weights_only=False); net.load_state_dict(_st['model'],strict=True); opt.load_state_dict(_st['opt'])"+NL+"    log('init etat',a.init_state,'pas',_st['step'],'meilleur',_st['best']); del _st"
for s in (a,c):
    assert t.count(s)==1, s
t=t.replace(a,b).replace(c,d)
t='# Copie de train_llmsvd_long.py avec --init-state (patch_train_llm2.py).'+NL+t
compile(t,dst,'exec')
open(dst+'.tmp','w',encoding='utf-8').write(t); os.replace(dst+'.tmp',dst); print('PATCH_OK')
