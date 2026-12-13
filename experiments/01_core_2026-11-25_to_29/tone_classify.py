# Classifieurs tonaux legers independants de W2V-BERT. A : a priori textuel par syllabe ; B : F0 + prosodie (Praat ou
# autocorrelation) ; C : mel seul ; D : F0 + mel + duree + energie + contexte. Regression logistique et LightGBM.
# Decalage/marge des segments et regularisation choisis sur l'ensemble de reglage uniquement. Sortie au format des sondes.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,csv,json,pickle,time,argparse,collections
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from score import tokens, _base_tone
from probe_lib import tone_class
from tone_lib import clip_features, cols, NFEAT, GROUPS, GROUP_ORDER
import lightgbm as lgb
ap=argparse.ArgumentParser()
ap.add_argument('--val-meta',default=S+'/diag_probe/val_meta.pkl'); ap.add_argument('--train-meta',default=S+'/diag_probe/A_meta.pkl')
ap.add_argument('--val-frames',required=True); ap.add_argument('--train-frames',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--procs',type=int,default=14); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--sweep-clips',type=int,default=3000)
a=ap.parse_args(); t00=time.time(); C=5
dev=torch.device('cuda',0) if torch.cuda.is_available() else torch.device('cpu'); torch.backends.cuda.matmul.allow_tf32=False
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
VM=pickle.load(open(a.val_meta,'rb'))['items']; TM=pickle.load(open(a.train_meta,'rb'))['items']
VO=pickle.load(open(a.val_frames+'_offs.pkl','rb'))['offs']; TO=pickle.load(open(a.train_frames+'_offs.pkl','rb'))['offs']
FR={'v':np.load(a.val_frames+'_frames.npy',mmap_mode='r'),'t':np.load(a.train_frames+'_frames.npy',mmap_mode='r')}
SPL=json.load(open(S+'/diag_probe/split.json')); CONF={c['id'] for c in SPL['val'] if c['split']=='confirm'}
assert not CONF & (set(VO)|set(TO)), 'confirmation extraite'
nref=max(c['ref_off']+len(c['ref_st']['cls']) for c in VM); ntop=max(c['top_off']+len(c['top_st']['cls']) for c in VM if c.get('top_st'))
def rows(f): return list(csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')))
BASE=collections.defaultdict(collections.Counter)
for ref in [r['transcription'] or '' for r in rows('Train_reliable') if r['recommended_validation']!='1']+[r['transcription'] or '' for r in rows('Train_religious') if r['book']!='JDG']:
    for t in tokens(ref,False): b,d=_base_tone(t); BASE[b][tone_class(d)]+=1
def prior(b):
    cnt=BASE.get(b,{}); n=sum(cnt.values()) if cnt else 0
    return (np.array([cnt.get(i,0) for i in range(C)],float)+1)/(n+C)
YREF=np.zeros(nref,int); SPR=np.empty(nref,dtype=object); PRB_R=np.zeros((nref,C),np.float32); PRB_T=np.zeros((ntop,C),np.float32)
for c in VM:
    o=c['ref_off']; n=len(c['ref_st']['cls']); YREF[o:o+n]=c['ref_st']['cls']; SPR[o:o+n]=c['split']
    PRB_R[o:o+n]=np.stack([prior(b) for b in c['ref_st']['bases']])
    if c.get('top_st') and c['top_st']['bases']: o=c['top_off']; PRB_T[o:o+len(c['top_st']['bases'])]=np.stack([prior(b) for b in c['top_st']['bases']])
TUR=SPR=='tune'; TER=SPR=='test'
JOBS=[]
def job(j):
    fr,off,T,A_,B_,s,m=JOBS[j]
    return j,clip_features(np.asarray(FR[fr][off:off+T]),A_,B_,s,m)
def build(fr,OF,items,which,s,m):
    global JOBS
    JOBS=[]; meta=[]
    for it in items:
        seg=it.get(which+'_seg')
        if seg is None or it['id'] not in OF: continue
        off,T=OF[it['id']]; JOBS.append((fr,off,T,list(seg[0]),list(seg[1]),s,m)); meta.append(it)
    out=[None]*len(JOBS)
    with Pool(a.procs) as p:
        for j,X in p.imap_unordered(job,range(len(JOBS)),chunksize=8): out[j]=X
    return out,meta
def stack_train(items,s,m):
    out,meta=build('t',TO,items,'ref',s,m)
    X=np.concatenate(out); y=np.concatenate([np.array(it['ref_st']['cls'],int) for it in meta]); assert len(X)==len(y); return X,y
def full_val(items,which,s,m,nrows):
    out,meta=build('v',VO,items,which,s,m); X=np.full((nrows,NFEAT),np.nan,np.float32); fl=np.zeros(nrows,bool)
    for Xc,it in zip(out,meta):
        o=it[which+'_off']; assert len(Xc)==len(it[which+'_st']['cls']); X[o:o+len(Xc)]=Xc; fl[o:o+len(Xc)]=True
    return X,fl
def ensure(X,y):
    for k in range(C):
        if not (y==k).any(): X=np.r_[X,np.nanmean(X,0,keepdims=True)]; y=np.r_[y,k]
    return X,y
def fit_lr(Xtr,ytr,Xtu,ytu,wds,pri):
    mu=np.nanmean(Xtr,0); sd=np.nanstd(Xtr,0); sd=np.where(sd>1e-6,sd,1.0)
    def nz(X): return np.nan_to_num((X-mu)/sd,nan=0.0,posinf=0.0,neginf=0.0)
    Xt=torch.from_numpy(nz(Xtr).astype(np.float32)).to(dev); Y=torch.from_numpy(ytr).long().to(dev)
    Xu=torch.from_numpy(nz(Xtu).astype(np.float32)).to(dev); Yu=torch.from_numpy(ytu).long().to(dev)
    best=None; grid=[]
    for wd in wds:
        W=torch.zeros(Xt.shape[1],C,device=dev,requires_grad=True); b=torch.log(torch.tensor(pri,dtype=torch.float32,device=dev).clamp(min=1e-6)).requires_grad_(True)
        opt=torch.optim.LBFGS([W,b],lr=1,max_iter=400,history_size=20,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-10)
        def clos():
            opt.zero_grad(); l=F.cross_entropy(Xt@W+b,Y)+wd*(W*W).sum(); l.backward(); return l
        opt.step(clos)
        with torch.no_grad():
            lu=torch.log_softmax(Xu@W+b,-1); nll=float(-lu[torch.arange(len(Yu),device=dev),Yu].mean()); acc=float((lu.argmax(1)==Yu).float().mean())
        grid.append(dict(wd=wd,reglage_nll=round(nll,5),reglage_acc=round(acc,4)))
        if best is None or nll<best[0]: best=(nll,wd,W.detach().cpu().numpy().astype(np.float64),b.detach().cpu().numpy().astype(np.float64))
    _,wd,W,b=best
    def pred(X):
        Z=nz(X)@W+b; Z=Z-Z.max(1,keepdims=True); P=np.exp(Z); return (P/P.sum(1,keepdims=True)).astype(np.float32)
    return pred,dict(wd=wd,grille=grid),dict(mu=mu,sd=sd,W=W,b=b)
def fit_gbm(Xtr,ytr,Xtu,ytu,rounds):
    p=dict(objective='multiclass',num_class=C,learning_rate=0.05,num_leaves=63,min_data_in_leaf=50,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,
        lambda_l2=1.0,num_threads=a.procs,verbose=-1,seed=a.seed)
    dtr=lgb.Dataset(Xtr,ytr,free_raw_data=False); dtu=lgb.Dataset(Xtu,ytu,reference=dtr)
    bst=lgb.train(p,dtr,num_boost_round=rounds,valid_sets=[dtu],callbacks=[lgb.early_stopping(50,verbose=False)])
    bi=int(bst.best_iteration or rounds)
    def pred(X): return bst.predict(X,num_iteration=bi).astype(np.float32)
    return pred,dict(best_iteration=bi),bst
# ---------- balayage decalage / marge (LR sur D, sous-ensemble d'entrainement, syllabes de reglage) ----------
SH=[0,4] if a.smoke else [-6,-3,0,3,6]; MG2=[0] if a.smoke else [0,4]
sub=[it for it in TM if it['id'] in TO and it.get('ref_seg')][:a.sweep_clips]
tune=[c for c in VM if c['split']=='tune']; cD=cols('D_all'); SW=[]
def sweep_one(s,m):
    Xtr,ytr=stack_train(sub,s,m); Xv,fl=full_val(tune,'ref',s,m,nref); mk=fl&TUR; Xtr,ytr=ensure(Xtr,ytr)
    _,inf,_=fit_lr(Xtr[:,cD],ytr,Xv[mk][:,cD],YREF[mk],[1e-3],np.bincount(ytr,minlength=C)/len(ytr))
    r=dict(decalage_ms=10*s,marge_ms=10*m,**inf['grille'][0]); SW.append(r); log('balayage',json.dumps(r)); return r['reglage_nll']
res={s:sweep_one(s,2) for s in SH}; bs=min(res,key=res.get); mres={2:res[bs]}
for m in MG2: mres[m]=sweep_one(bs,m)
bm=min(mres,key=mres.get); log('retenu decalage',10*bs,'ms marge',10*bm,'ms')
# ---------- modeles finaux ----------
trn=[it for it in TM if it['id'] in TO and it.get('ref_seg')]
Xtr,ytr=stack_train(trn,bs,bm); XR,fR=full_val(VM,'ref',bs,bm,nref); XT,fT=full_val([c for c in VM if c.get('top_st')],'top',bs,bm,ntop)
Xtr,ytr=ensure(Xtr,ytr); pri=np.bincount(ytr,minlength=C)/len(ytr); mk=fR&TUR
log('entrainement syllabes',len(ytr),'repartition',np.round(pri,4).tolist(),'val ref sans trames',int((~fR).sum()),'top sans trames',int((~fT).sum()))
OUT=dict(keys=[],ref={},top={},info={},decalage_ms=10*bs,marge_ms=10*bm,balayage=SW)
MOD=dict(shift=bs,margin=bm,lr={},gbm={})
def acc(Pm,msk): return round(float((Pm[msk].argmax(1)==YREF[msk]).mean()),4) if msk.any() else None
def nll(Pm,msk): return round(float(-np.log(np.clip(Pm[msk][np.arange(int(msk.sum())),YREF[msk]],1e-9,1)).mean()),5) if msk.any() else None
def store(key,src,ci,cfg,Pr,Pt,inf):
    Pr=Pr.copy(); Pt=Pt.copy(); Pr[~fR]=PRB_R[~fR]; Pt[~fT]=PRB_T[~fT]
    i=dict(source=src,couche=ci,config=cfg,reglage_acc=acc(Pr,TUR&fR),reglage_nll=nll(Pr,TUR&fR),test_acc=acc(Pr,TER&fR),test_nll=nll(Pr,TER&fR),syllabes_entrainement=int(len(ytr)),**inf)
    OUT['ref'][key]=Pr; OUT['top'][key]=Pt; OUT['keys'].append(key); OUT['info'][key]=i; log('CLE',key,json.dumps({k:v for k,v in i.items() if k!='grille'}))
store('A_prior','prior',0,'A_prior',PRB_R,PRB_T,{})
WDS=[1e-3] if a.smoke else [1e-4,1e-3,1e-2]; RND=60 if a.smoke else 2000
for cfg,ci in (('B_praat',1),('B_ac',2),('C_mel',3),('D_all',4)):
    cc=cols(cfg)
    pred,inf,par=fit_lr(Xtr[:,cc],ytr,XR[mk][:,cc],YREF[mk],WDS,pri); store('LR_'+cfg,'LR',ci,cfg,pred(XR[:,cc]),pred(XT[:,cc]),inf); MOD['lr'][cfg]=dict(cols=cc,**par)
    pred,inf,bst=fit_gbm(Xtr[:,cc],ytr,XR[mk][:,cc],YREF[mk],RND)
    if cfg=='D_all':
        g=bst.feature_importance('gain',iteration=inf['best_iteration']); grp={}
        for name,(lo,hi) in GROUPS.items(): grp[name]=float(g[[j for j,c in enumerate(cc) if lo<=c<hi]].sum())
        tot=sum(grp.values()) or 1; inf['importance_gain_par_groupe_pct']={k:round(100*v/tot,1) for k,v in grp.items()}
    store('GBM_'+cfg,'GBM',ci,cfg,pred(XR[:,cc]),pred(XT[:,cc]),inf); MOD['gbm'][cfg]=dict(cols=cc,model=bst.model_to_string(num_iteration=inf['best_iteration']),best_iteration=inf['best_iteration'])
pickle.dump(OUT,open(a.out,'wb')); pickle.dump(MOD,open(a.out.replace('.pkl','_models.pkl'),'wb'))
print('FIN_CLASSIFY',len(OUT['keys']),'duree %.0fs'%(time.time()-t00),flush=True)
