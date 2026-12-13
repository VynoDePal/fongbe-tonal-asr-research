# Cree train_w2vbert_sc2.py a partir de train_w2vbert_sc.py : option --init-state (modele + optimiseur d'un state.pt,
# compteurs remis a zero : pas, epoque, meilleur score, plateau). --resume reste prioritaire si out/state.pt existe.
S='/workspace/zindi/scripts/'
t=open(S+'train_w2vbert_sc.py',encoding='utf-8').read()
R=[
("ap.add_argument('--resume',action='store_true')\n","ap.add_argument('--resume',action='store_true')\nap.add_argument('--init-state',default='')\n"),
("opt=bnb.optim.AdamW8bit([{'params':enc,'lr':0.0},{'params':head,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)\n",
 "opt=bnb.optim.AdamW8bit([{'params':enc,'lr':0.0},{'params':head,'lr':0.0}],betas=(0.9,0.98),eps=1e-8,weight_decay=0.0)\n"
 "if a.init_state and not (a.resume and os.path.exists(a.out+'/state.pt')):\n"
 "    _st=torch.load(a.init_state,map_location='cpu',weights_only=False); model.load_state_dict(_st['model']); opt.load_state_dict(_st['opt'])\n"
 "    log('init etat',a.init_state,'pas',_st['step'],'meilleur',_st['best']); del _st\n"),
]
for x,y in R:
    assert t.count(x)==1,(t.count(x),x[:80]); t=t.replace(x,y)
t='# Copie de train_w2vbert_sc.py avec --init-state (prolongement depuis un state.pt sans reprendre ses compteurs).\n'+t
open(S+'train_w2vbert_sc2.py','x',encoding='utf-8').write(t); print('PATCH_TRAIN_SC2_OK')
