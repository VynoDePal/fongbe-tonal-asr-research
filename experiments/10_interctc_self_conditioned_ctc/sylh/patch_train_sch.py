# Cree train_w2vbert_sch.py a partir de train_w2vbert_sc2.py : branche syllabes sans tons (scctc_h.py), perte CTC syllabique
# intermediaire, tete et reinjection syllabiques dans un groupe d'optimiseur ajoute apres le chargement de --init-state.
S='/workspace/zindi/scripts/'
t=open(S+'train_w2vbert_sc2.py',encoding='utf-8').read()
R=[
("import scctc\n","import scctc\nimport scctc_h\n"),
("ap.add_argument('--init-state',default='')\n","ap.add_argument('--init-state',default='')\nap.add_argument('--syl-taps',default='8,16')\nap.add_argument('--syl-weight',type=float,default=0.15)\nap.add_argument('--syl-lr',type=float,default=5e-4)\nap.add_argument('--syl-vocab',required=True)\n"),
("n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]\n",
 "n0=len(train); train=[x for x in train if x['dur']<=a.max_utt and feasible(x)]\n"
 "SYLV=json.load(open(a.syl_vocab,encoding='utf-8'))['symbols']; SYLI={s:i for i,s in enumerate(SYLV)}\n"
 "for x in train: x['sids']=[SYLI.get(s,1) for s in scctc_h.syl_bases(x['ref'])]\n"
 "_ns=sum(len(x['sids']) for x in train)\n"
 "log('syllabes vocab',len(SYLV),'cibles moyennes %.2f'%(_ns/max(1,len(train))),'inconnues %.4f'%(sum(1 for x in train for s in x['sids'] if s==1)/max(1,_ns)))\n"),
("scctc.install(model,[int(x) for x in a.sc_taps.split(',') if x],bool(a.sc_cond));",
 "scctc_h.install(model,[int(x) for x in a.sc_taps.split(',') if x],[int(x) for x in a.syl_taps.split(',') if x],len(SYLV)); log('syl_taps',model.config.sc_syl_taps,'syl_n',model.config.sc_syl_n,'poids',a.syl_weight,'lr',a.syl_lr);"),
("head=list(model.lm_head.parameters())+(list(_sc.parameters()) if _sc is not None else []); hid={id(p) for p in head}",
 "head=list(model.lm_head.parameters())+(list(_sc.parameters()) if _sc is not None else []); _en=model.wav2vec2_bert.encoder; SYLP=list(_en.sc_syl_head.parameters())+list(_en.sc_syl_cond.parameters()); hid={id(p) for p in head+SYLP}"),
("model.load_state_dict(_st['model']); opt.load_state_dict(_st['opt'])",
 "_mk=model.load_state_dict(_st['model'],strict=False); assert not _mk.unexpected_keys and all('sc_syl' in k for k in _mk.missing_keys),_mk; log('cles nouvelles',len(_mk.missing_keys)); opt.load_state_dict(_st['opt'])"),
("    log('init etat',a.init_state,'pas',_st['step'],'meilleur',_st['best']); del _st\n",
 "    log('init etat',a.init_state,'pas',_st['step'],'meilleur',_st['best']); del _st\nopt.add_param_group({'params':SYLP,'lr':0.0}); log('groupe syllabes',sum(p.numel() for p in SYLP))\n"),
("opt.param_groups[1]['lr']=h\n","opt.param_groups[1]['lr']=h\n        for _g in opt.param_groups[2:]: _g['lr']=h*a.syl_lr/a.head_lr\n"),
("        loss=(1-a.sc_weight)*lf+a.sc_weight*sum(_c(z) for z in zs)/len(zs) if zs else lf\n",
 "        loss=(1-a.sc_weight)*lf+a.sc_weight*sum(_c(z) for z in zs)/len(zs) if zs else lf\n"
 "        _zs=model.wav2vec2_bert.encoder.sc_syl_logits\n"
 "        _S=[train[i]['sids'] for i in ix]; ST=torch.tensor([s for q in _S for s in q],dtype=torch.long,device=dev); SLN=torch.tensor([len(q) for q in _S],dtype=torch.long,device=dev)\n"
 "        ls=sum(F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),ST,fl,SLN,blank=0,reduction='mean',zero_infinity=True) for z in _zs)/len(_zs)\n"
 "        loss=loss+a.syl_weight*ls\n"),
("histf.append(lf.item())","histf.append(lf.item()); histsy.append(ls.item())"),
("hist=[]; histf=[];","hist=[]; histf=[]; histsy=[];"),
("'finale %.3f'%(sum(histf[-a.log_every:])/len(histf[-a.log_every:])),",
 "'finale %.3f'%(sum(histf[-a.log_every:])/len(histf[-a.log_every:])),'syl %.3f'%(sum(histsy[-a.log_every:])/max(1,len(histsy[-a.log_every:]))),"),
]
for x,y in R:
    assert t.count(x)==1,(t.count(x),x[:80]); t=t.replace(x,y)
t='# Copie de train_w2vbert_sc2.py : branche intermediaire syllabes sans tons (scctc_h.py) en plus des brouillons caracteres.\n'+t
open(S+'train_w2vbert_sch.py','x',encoding='utf-8').write(t); print('PATCH_TRAIN_SCH_OK')
