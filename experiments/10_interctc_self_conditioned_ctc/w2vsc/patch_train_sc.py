# Cree train_w2vbert_sc.py a partir de train_w2vbert_jml.py : InterCTC + Self-Conditioned CTC (scctc.py), journal de la perte finale,
# reprise complete (modele, optimiseur, epoque, position dans l'epoque, meilleur score, plateau, arret) depuis out/state.pt.
S='/workspace/zindi/scripts/'
t=open(S+'train_w2vbert_jml.py',encoding='utf-8').read()
R=[
("from score import measure\n","from score import measure\nsys.path.append(S+'/scripts')\nimport scctc\n"),
("ap.add_argument('--base',default=S+'/model/w2v-bert-2.0')\n","ap.add_argument('--base',default=S+'/model/w2v-bert-2.0')\nap.add_argument('--sc-taps',default='8,12,16,20')\nap.add_argument('--sc-weight',type=float,default=0.3)\nap.add_argument('--sc-cond',type=int,default=1)\nap.add_argument('--resume',action='store_true')\n"),
("if a.init:\n    model.load_state_dict(","scctc.install(model,[int(x) for x in a.sc_taps.split(',') if x],bool(a.sc_cond)); log('sc_taps',model.config.sc_taps,'sc_cond',model.config.sc_cond,'poids',a.sc_weight)\nif a.init:\n    model.load_state_dict("),
("head=list(model.lm_head.parameters()); hid={id(p) for p in head}","_sc=model.wav2vec2_bert.encoder.sc_cond\nhead=list(model.lm_head.parameters())+(list(_sc.parameters()) if _sc is not None else []); hid={id(p) for p in head}"),
("        lp=F.log_softmax(lg.float(),-1).transpose(0,1)\n        loss=F.ctc_loss(lp,T.to(dev),fl,TL.to(dev),blank=0,reduction='mean',zero_infinity=True)\n",
 "        TT=T.to(dev); TLL=TL.to(dev)\n        def _c(z): return F.ctc_loss(F.log_softmax(z.float(),-1).transpose(0,1),TT,fl,TLL,blank=0,reduction='mean',zero_infinity=True)\n        lf=_c(lg); zs=model.wav2vec2_bert.encoder.sc_logits\n        loss=(1-a.sc_weight)*lf+a.sc_weight*sum(_c(z) for z in zs)/len(zs) if zs else lf\n"),
("        step+=1; audio+=float(fl.sum())*0.02; hist.append(loss.item())","        step+=1; eb+=1; audio+=float(fl.sum())*0.02; hist.append(loss.item()); histf.append(lf.item())"),
("'gn %.2f'%float(gn),","'finale %.3f'%(sum(histf[-a.log_every:])/len(histf[-a.log_every:])),'gn %.2f'%float(gn),"),
("bad=0; STOP=False; step=0; epoch=0; best=1e9; t0=time.time(); hist=[]; audio=0.0; skipped=0\nds=DS(train); model.train()\n",
 "bad=0; STOP=False; step=0; epoch=0; best=1e9; t0=time.time(); hist=[]; histf=[]; audio=0.0; skipped=0; eb=0\n"
 "SP=a.out+'/state.pt'\n"
 "if a.resume and os.path.exists(SP):\n"
 "    st=torch.load(SP,map_location='cpu',weights_only=False)\n"
 "    model.load_state_dict(st['model']); opt.load_state_dict(st['opt'])\n"
 "    step=st['step']; epoch=st['epoch']; eb=st['eb']; best=st['best']; bad=st['bad']; audio=st['audio']; skipped=st['skipped']; STOP=st['stop']; DECAY[0]=st['decay']; t0=time.time()-st['elapsed']\n"
 "    del st; torch.manual_seed(a.seed+1000003*rank+step)\n"
 "    log('reprise pas',step,'epoque',epoch,'lot',eb,'meilleur',best,'sans_gain',bad,'decroissance',DECAY[0],'arret',STOP)\n"
 "dist.barrier()\n"
 "def save_state():\n"
 "    if rank==0:\n"
 "        torch.save({'model':model.state_dict(),'opt':opt.state_dict(),'step':step,'epoch':epoch,'eb':eb,'best':best,'bad':bad,'audio':audio,'skipped':skipped,'stop':STOP,'decay':DECAY[0],'elapsed':time.time()-t0,'args':vars(a)},SP+'.tmp'); os.replace(SP+'.tmp',SP)\n"
 "    dist.barrier()\n"
 "ds=DS(train); model.train()\n"),
("batch_sampler=b[rank:nb:world],","batch_sampler=b[rank:nb:world][eb:],"),
("            dist.barrier()\n    epoch+=1\n","            dist.barrier(); save_state()\n    epoch+=1; eb=0\n"),
]
for x,y in R:
    assert t.count(x)==1,(t.count(x),x[:80]); t=t.replace(x,y)
t='# Copie de train_w2vbert_jml.py : InterCTC + Self-Conditioned CTC (scctc.py) et reprise complete (--resume, out/state.pt).\n'+t
open(S+'train_w2vbert_sc.py','x',encoding='utf-8').write(t); print('PATCH_TRAIN_OK')
