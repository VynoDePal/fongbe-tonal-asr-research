# Sondes lineaires independantes (regression logistique multinomiale, 5 classes de ton) par couche et par source.
# Regularisation choisie sur les syllabes de reference de l'ensemble de reglage uniquement.
import os, sys, json, pickle, time, argparse
import numpy as np, torch, torch.nn.functional as F
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from probe_lib import LAYERS
ap=argparse.ArgumentParser()
ap.add_argument('--val',required=True); ap.add_argument('--train',action='append',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--wd',default='1e-5,1e-4,1e-3,1e-2'); ap.add_argument('--max-rows',type=int,default=250000); ap.add_argument('--seed',type=int,default=20261129)
a=ap.parse_args(); dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=False; C=5
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
VM=pickle.load(open(a.val+'_meta.pkl','rb'))['items']
tr_rows=[]; tr_y=[]; te_rows=[]; te_y=[]
for c in VM:
    if not c.get('ref_seg'): continue
    rr=list(range(c['ref_off'],c['ref_off']+len(c['ref_st']['cls'])))
    if c['split']=='tune': tr_rows+=rr; tr_y+=c['ref_st']['cls']
    else: te_rows+=rr; te_y+=c['ref_st']['cls']
TU=torch.tensor(tr_rows,device=dev); TUY=torch.tensor(tr_y,device=dev); TE=torch.tensor(te_rows,device=dev); TEY=torch.tensor(te_y,device=dev)
Vr=np.load(a.val+'_ref.npy',mmap_mode='r'); Vt=np.load(a.val+'_top.npy',mmap_mode='r')
log('val ref',Vr.shape,'top',Vt.shape,'syllabes reglage',len(tr_rows),'test',len(te_rows))
WD=[float(x) for x in a.wd.split(',')]; OUT=dict(keys=[],ref={},top={},info={})
for spec in a.train:
    src,pref=spec.split('=',1); M=pickle.load(open(pref+'_meta.pkl','rb'))['items']
    rows=[]; y=[]
    for c in M:
        if c.get('ref_seg'): rows+=list(range(c['ref_off'],c['ref_off']+len(c['ref_st']['cls']))); y+=c['ref_st']['cls']
    rows=np.array(rows); y=np.array(y)
    if len(rows)>a.max_rows:
        sel=np.sort(np.random.default_rng(a.seed).choice(len(rows),a.max_rows,replace=False)); rows=rows[sel]; y=y[sel]
    Xall=np.load(pref+'_ref.npy',mmap_mode='r'); prior=np.bincount(y,minlength=C)/len(y)
    log('source',src,'syllabes',len(rows),'repartition',np.round(prior,4).tolist())
    Y=torch.from_numpy(y).to(dev)
    for li,l in enumerate(LAYERS):
        X=torch.from_numpy(Xall[rows,li].astype(np.float32)).to(dev); mu=X.mean(0); sd=X.std(0)+1e-5; X=(X-mu)/sd
        R=(torch.from_numpy(Vr[:,li].astype(np.float32)).to(dev)-mu)/sd; T_=(torch.from_numpy(Vt[:,li].astype(np.float32)).to(dev)-mu)/sd
        grid=[]; best=None
        for wd in WD:
            W=torch.zeros(X.shape[1],C,device=dev,requires_grad=True); b=torch.log(torch.tensor(prior,dtype=torch.float32,device=dev).clamp(min=1e-6)).requires_grad_(True)
            opt=torch.optim.LBFGS([W,b],lr=1,max_iter=500,history_size=20,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-10)
            def clos():
                opt.zero_grad(); loss=F.cross_entropy(X@W+b,Y)+wd*(W*W).sum(); loss.backward(); return loss
            opt.step(clos)
            with torch.no_grad():
                tra=float(((X@W+b).argmax(1)==Y).float().mean()); lr_=torch.log_softmax(R@W+b,-1)
                nll=float(-lr_[TU,TUY].mean()) if len(tr_rows) else 0.0; acc=float((lr_[TU].argmax(1)==TUY).float().mean()) if len(tr_rows) else 0.0
                tacc=float((lr_[TE].argmax(1)==TEY).float().mean()) if len(te_rows) else 0.0
            grid.append(dict(wd=wd,train_acc=round(tra,4),reglage_nll=round(nll,5),reglage_acc=round(acc,4),test_acc=round(tacc,4)))
            if best is None or nll<best[0]: best=(nll,wd,W.detach().clone(),b.detach().clone(),grid[-1])
        _,wd,W,b,g=best; key='%s_L%d'%(src,l)
        with torch.no_grad():
            OUT['ref'][key]=torch.softmax(R@W+b,-1).cpu().numpy().astype(np.float32); OUT['top'][key]=torch.softmax(T_@W+b,-1).cpu().numpy().astype(np.float32)
        OUT['keys'].append(key); OUT['info'][key]=dict(source=src,couche=l,wd=wd,prior=prior.tolist(),syllabes_entrainement=int(len(rows)),choisi=g,grille=grid)
        log('sonde',key,json.dumps(g))
        del X,R,T_; torch.cuda.empty_cache()
    del Xall
pickle.dump(OUT,open(a.out,'wb')); print('FIN_TRAIN_PROBES',len(OUT['keys']),flush=True)
