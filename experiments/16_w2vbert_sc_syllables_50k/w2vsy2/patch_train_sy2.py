# Cree scripts/train_w2vbert_sy2.py depuis train_w2vbert_sch.py : --init-state accepte un state.pt qui contient deja
# le groupe d'optimiseur de la tete syllabes (cas d'un prolongement de w2vsy). Refuse d'ecraser un fichier existant.
import os, sys
src = 'scripts/train_w2vbert_sch.py'; dst = 'scripts/train_w2vbert_sy2.py'
if os.path.exists(dst) or os.path.exists(dst + '.tmp'): sys.exit('DEJA_PRESENT')
t = open(src, encoding='utf-8').read()
e = "if a.init_state and not (a.resume and os.path.exists(a.out+'/state.pt')):"
a = "log('cles nouvelles',len(_mk.missing_keys)); opt.load_state_dict(_st['opt'])"
b = "log('cles nouvelles',len(_mk.missing_keys))\n    if len(_st['opt']['param_groups'])==3: opt.add_param_group({'params':SYLP,'lr':0.0}); SYG[0]=True\n    opt.load_state_dict(_st['opt'])"
c = "opt.add_param_group({'params':SYLP,'lr':0.0}); log('groupe syllabes',sum(p.numel() for p in SYLP))"
d = "if not SYG[0]: opt.add_param_group({'params':SYLP,'lr':0.0})\nlog('groupe syllabes',sum(p.numel() for p in SYLP),'repris' if SYG[0] else 'nouveau')"
for s in (e, a, c):
    assert t.count(s) == 1, s
t = t.replace(e, 'SYG=[False]\n' + e).replace(a, b).replace(c, d)
t = '# Copie de train_w2vbert_sch.py : --init-state accepte un state.pt contenant deja le groupe syllabes (patch_train_sy2.py).\n' + t
compile(t, dst, 'exec')
open(dst + '.tmp', 'w', encoding='utf-8').write(t); os.replace(dst + '.tmp', dst); print('PATCH_OK')
