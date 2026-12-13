# Cree scripts/train_sv2.py depuis train_sv.py : --init-state charge le modele et l'optimiseur d'un state.pt
# (prolongement de runs/sv) sans reprendre ses compteurs. Refuse d'ecraser un fichier existant.
import os, sys
src = 'scripts/train_sv.py'; dst = 'scripts/train_sv2.py'
if os.path.exists(dst) or os.path.exists(dst + '.tmp'): sys.exit('DEJA_PRESENT')
t = open(src, encoding='utf-8').read()
a = "ap.add_argument('--src',default=S+'/model/SenseVoiceSmall')"
b = a + "\nap.add_argument('--init-state',default='')"
c = "opt=bnb.optim.AdamW8bit([{'params':enc,'lr':0.0},{'params':head,'lr':0.0},{'params':SYLP,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)"
d = c + "\nif a.init_state and not (a.resume and os.path.exists(a.out+'/state.pt')):\n    _st=torch.load(a.init_state,map_location='cpu',weights_only=False); model.load_state_dict(_st['model'],strict=True); opt.load_state_dict(_st['opt'])\n    log('init etat',a.init_state,'pas',_st['step'],'meilleur',_st['best']); del _st"
for s in (a, c):
    assert t.count(s) == 1, s
t = t.replace(a, b).replace(c, d)
t = '# Copie de train_sv.py avec --init-state (patch_train_sv2.py).\n' + t
compile(t, dst, 'exec')
open(dst + '.tmp', 'w', encoding='utf-8').write(t); os.replace(dst + '.tmp', dst); print('PATCH_OK')
