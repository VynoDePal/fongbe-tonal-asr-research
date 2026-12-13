# Reclasseur appris (LightGBM LambdaRank) du N-best avg70 + KenLM A_5 (faisceau 32 -> 16) sur la validation (3590 clips).
# Validation croisee par groupes : locuteurs (general), chapitres ou locuteurs (religieux) ; predictions hors pli.
# Systemes : production (rang 0), avg70 + KD reglage actuel (marge <= 0.457), fusions lineaires re-reglees par pli (temoins),
# reclasseur sans KD (tous les clips), reclasseur avec KD sur les seules tranches deja verifiees par KD (meme RTF).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,json,pickle,math,argparse,time,csv
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
try:
    from score import _base_tone
except Exception:
    _base_tone=None
ap=argparse.ArgumentParser()
ap.add_argument('--nb',default=S+'/diag_wnb/nb_all_avg70.pkl')
ap.add_argument('--lp',default=S+'/lm/val_logprobs_kd_int8.pkl')
ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl')
ap.add_argument('--out',required=True)
ap.add_argument('--procs',type=int,default=12); ap.add_argument('--folds',type=int,default=5); ap.add_argument('--seeds',type=int,default=3)
ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261201)
ap.add_argument('--old-margin',type=float,default=0.45702280932724904)
A=ap.parse_args(); t00=time.time()
def r5(v): return round(float(v),5)
def log(*x): print('%5.0fs'%(time.time()-t00),*x,flush=True)
D0=pickle.load(open(A.lp,'rb')); LP={x['id']:x['lp'] for x in D0['items']}; DUR={x['id']:float(x['dur']) for x in D0['items']}; KVOC=D0['vocab']; del D0
NB=pickle.load(open(A.nb,'rb')); VOC=NB['vocab']; ITEMS=NB['items']; del NB
assert VOC==KVOC, 'vocabulaires differents'
SYM={s:i for i,s in enumerate(VOC)}
def exact(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def ntone(tk):
    if _base_tone is None: return 0
    try: return sum(1 for z in tk if _base_tone(z)[1])
    except Exception: return 0
def job(i):
    x=ITEMS[i]; R=tokens(x['ref'],False)
    H=sorted([h for h in x['hyps'] if h.get('rank32',-1)>=0],key=lambda h:h['rank32'])
    if not R or not H or H[0]['rank32']!=0: return None
    texts=[h['text'] for h in H]; TK=[tokens(t,False) for t in texts]; n=len(H)
    lp=LP.get(x['id'])
    kd=exact(torch.log_softmax(torch.from_numpy(lp.astype(np.float32)).double(),-1),texts) if lp is not None else np.full(n,np.nan)
    Dm=np.zeros((n,n),np.float32)
    for a in range(n):
        for b in range(a+1,n): Dm[a,b]=Dm[b,a]=_distance(TK[a],TK[b])
    return dict(id=x['id'],gen=x['group']=='general',w=math.sqrt(len(R)),dur=DUR.get(x['id'],float(x['dur'])),
        err=np.array([_distance(R,tk)/len(R) for tk in TK]),rank=np.array([h['rank32'] for h in H],float),
        comb=np.array([h['comb32'] for h in H],float),ctc=np.array([h['ctc'] for h in H],float),lm=np.array([h['lmU'] for h in H],float),
        nw=np.array([h['nw'] for h in H],float),noov=np.array([h.get('noov',0) for h in H],float),kd=np.asarray(kd,float),
        ns=np.array([len(tk) for tk in TK],float),tn=np.array([ntone(tk) for tk in TK],float),D=Dm)
with Pool(A.procs) as p: CL=[c for c in p.map(job,range(len(ITEMS)),chunksize=8) if c is not None]
ITEMS=None; LP=None
N=len(CL); log('clips',N,'tons detectes',int(sum(c['tn'].sum() for c in CL)))
META={}
for r in csv.DictReader(open(S+'/data/Train_reliable.csv',encoding='utf-8-sig')): META[r['id']]=('spk:'+r['speaker_id'],'spk:'+r['speaker_id'])
for r in csv.DictReader(open(S+'/data/Train_religious.csv',encoding='utf-8-sig')): META[r['id']]=('spk:'+r['speaker_id'],'chap:'+r['book']+'_'+r['chapter'])
GEN=np.array([c['gen'] for c in CL]); W=np.array([c['w'] for c in CL]); DU=np.array([c['dur'] for c in CL]); nh=np.array([len(c['err']) for c in CL])
nrs=len({META[c['id']][0] for c in CL if not c['gen']})
GRP=np.array([META[c['id']][0] if (c['gen'] or nrs>=2*A.folds) else META[c['id']][1] for c in CL])
log('groupes general',len(set(GRP[GEN])),'religieux',len(set(GRP[~GEN])),'(locuteurs religieux',nrs,')')
TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}
TUNE=np.array([c['id'] in TID for c in CL]); EVAL=~TUNE; ALL=np.ones(N,bool); AR=np.arange(N)
WT=np.where(GEN,W/W[GEN].sum(),0.5*W/W[~GEN].sum())
K=int(nh.max())
def pad(key):
    M=np.full((N,K),np.nan)
    for i,c in enumerate(CL): M[i,:nh[i]]=c[key]
    return M
ERR=pad('err'); CTC=pad('ctc'); LM=pad('lm'); NW=pad('nw'); COMB=pad('comb'); KDM=np.nan_to_num(pad('kd'),nan=-1e4); P=~np.isnan(ERR)
e_prod=ERR[:,0]; e_orac=np.nanmin(ERR,1)
def margin(c):
    s=np.sort(c['comb'])[::-1]; return float(s[0]-s[1]) if len(s)>1 else 1e9
MARG=np.array([margin(c) for c in CL]); G=MARG<=A.old_margin
log('part audio verifiee par KD %.3f'%(DU[G].sum()/DU.sum()))
def comp(e,sel):
    g=sel&GEN; r=sel&~GEN; a=(W[g]*e[g]).sum()/W[g].sum(); b=(W[r]*e[r]).sum()/W[r].sum()
    return dict(general=r5(a),religieux=r5(b),composite=r5(a+0.5*b))
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN
    return (EV[:,g]*W[g]).sum(1)/W[g].sum()+0.5*(EV[:,r]*W[r]).sum(1)/W[r].sum()
def pick(Sc): return np.where(P,np.nan_to_num(Sc,nan=-1e18),-np.inf).argmax(1)
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]; LAM=[0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0]
CFG_KD=[('lin',a,b,l) for a,b in AB for l in LAM]+[('beam',0,0,l) for l in LAM]
CFG_NO=[('lin',a,b,0.0) for a,b in AB]+[('beam',0,0,0.0)]
def sc(c):
    base=COMB if c[0]=='beam' else CTC+c[1]*LM+c[2]*NW
    return base+c[3]*KDM if c[3]>0 else base
EV_KD=np.stack([ERR[AR,pick(sc(c))] for c in CFG_KD]); EV_NO=np.stack([ERR[AR,pick(sc(c))] for c in CFG_NO])
FIX=CFG_KD.index(('lin',0.5,0.5,0.3)); e_S1=np.where(G,EV_KD[FIX],e_prod)
log('controle avg70 + KD reglage actuel, test 2590',comp(e_S1,EVAL))
rng=np.random.default_rng(A.seed); FOLD=np.full(N,-1)
for gm in (GEN,~GEN):
    ug,cnt=np.unique(GRP[gm],return_counts=True); order=sorted(rng.permutation(len(ug)).tolist(),key=lambda j:-cnt[j]); load=np.zeros(A.folds)
    for j in order:
        f=int(np.argmin(load)); load[f]+=cnt[j]; FOLD[gm&(GRP==ug[j])]=f
log('clips par pli',np.bincount(FOLD).tolist())
def cv_linear(EVM,gated,cfgs):
    out=np.zeros(N); ch=[]
    EG=np.where(G[None,:],EVM,e_prod[None,:]) if gated else EVM
    for f in range(A.folds):
        tr=FOLD!=f; te=FOLD==f; b=int(np.argmin(compv(EG,tr))); out[te]=EG[b][te]; ch.append(cfgs[b])
    return out,ch
lin_no,cfg_no=cv_linear(EV_NO,False,CFG_NO); lin_kd,cfg_kd=cv_linear(EV_KD,True,CFG_KD)
log('reglages lineaires par pli sans KD',cfg_no,'avec KD',cfg_kd)
NAMES_NO=['rang','comb_ecart','ctc_ecart','lm_ecart','mots_vs_r0','hors_vocab','ctc_par_syl','lm_par_mot','syl_vs_r0','syl_par_s','part_tons','risque_mbr','dist_moy','dist_r0','posterieur','marge_clip','nb_hyp','duree','fusion_ecart']
NAMES_KD=NAMES_NO+['kd_ecart','kd_par_syl','kd_vs_r0','fusion_kd_ecart','kd_rang']
def feats(c,kd):
    n=len(c['err']); comb=c['comb']; ctc=c['ctc']; lm=c['lm']; nw=c['nw']; ns=np.maximum(c['ns'],1.0); Dm=c['D'].astype(float); ns0=ns[0]
    p=np.exp(comb-comb.max()); p=p/p.sum(); fus=ctc+0.5*lm+0.5*nw; mg=min(margin(c),50.0)
    cols=[c['rank'],comb-comb.max(),ctc-ctc.max(),lm-lm.max(),nw-nw[0],c['noov'],ctc/ns,lm/np.maximum(nw,1.0),ns-ns0,ns/max(c['dur'],0.5),c['tn']/ns,
          (Dm*p[None,:]).sum(1)/ns0,Dm.mean(1)/ns0,Dm[:,0]/ns0,p,np.full(n,mg),np.full(n,float(n)),np.full(n,c['dur']),fus-fus.max()]
    if kd:
        k=np.where(np.isfinite(c['kd']),c['kd'],-1e4); fk=fus+0.3*k; rk=np.empty(n); rk[np.argsort(-k)]=np.arange(n)
        cols+=[k-k.max(),k/ns,k-k[0],fk-fk.max(),rk]
    return np.stack([np.asarray(x,float) for x in cols],1)
FNO=[feats(c,False) for c in CL]; FKD=[feats(c,True) for c in CL]
def lab(c):
    e=c['err']; lo,hi=e.min(),e.max()
    return np.rint(8*(hi-e)/(hi-lo)).astype(int) if hi>lo else np.full(len(e),8)
LAB=[lab(c) for c in CL]
import lightgbm as lgb
log('lightgbm',lgb.__version__)
PAR=dict(objective='lambdarank',metric='None',learning_rate=0.03,num_leaves=15,min_data_in_leaf=40,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=1.0,verbose=-1,num_threads=12,lambdarank_truncation_level=16)
def mk(idx,FE):
    return np.concatenate([FE[i] for i in idx]),np.concatenate([LAB[i] for i in idx]),np.concatenate([np.full(nh[i],WT[i]*N) for i in idx]),[int(nh[i]) for i in idx]
def make_feval(idx):
    offs=np.cumsum([0]+[int(nh[i]) for i in idx]); errs=[CL[i]['err'] for i in idx]; ws=[WT[i] for i in idx]; tot=sum(ws)
    def fe(preds,ds):
        s=0.0
        for k in range(len(idx)): s+=ws[k]*errs[k][int(np.argmax(preds[offs[k]:offs[k+1]]))]
        return 'werr',s/tot,False
    return fe
def fit_predict(tr,te,FE,seed,imp):
    rr=np.random.default_rng(seed); ug=np.unique(GRP[tr]); rr.shuffle(ug); va=set(); c=0
    for gname in ug:
        if c>=0.15*len(tr): break
        va.add(gname); c+=int((GRP[tr]==gname).sum())
    inva=np.array([GRP[i] in va for i in tr]); itr=tr[~inva]; iva=tr[inva]
    X,y,w,g=mk(itr,FE); dtr=lgb.Dataset(X,y,weight=w,group=g,free_raw_data=False)
    Xv,yv,wv,gv=mk(iva,FE); dva=lgb.Dataset(Xv,yv,weight=wv,group=gv,reference=dtr)
    bst=lgb.train(dict(PAR,seed=seed,bagging_seed=seed,feature_fraction_seed=seed),dtr,num_boost_round=1500,valid_sets=[dva],valid_names=['va'],feval=make_feval(iva),callbacks=[lgb.early_stopping(100,verbose=False)])
    it=max(1,int(bst.best_iteration or 0)); imp+=bst.feature_importance('gain',iteration=it)
    return bst.predict(np.concatenate([FE[i] for i in te]),num_iteration=it),it
CH={}; IMP={}; ITS={}
for name,FE in (('sans_kd',FNO),('kd',FKD)):
    ch=np.zeros(N,int); imp=np.zeros(FE[0].shape[1]); its=[]
    for f in range(A.folds):
        tr=np.where(FOLD!=f)[0]; te=np.where(FOLD==f)[0]; acc=None
        for s in range(A.seeds):
            pr,it=fit_predict(tr,te,FE,A.seed+100*f+s,imp); its.append(it); acc=pr if acc is None else acc+pr
        offs=np.cumsum([0]+[int(nh[i]) for i in te])
        for k,i in enumerate(te): ch[i]=int(np.argmax(acc[offs[k]:offs[k+1]]))
        log('reclasseur',name,'pli',f,'iterations',its[-A.seeds:])
    CH[name]=ch; IMP[name]=imp; ITS[name]=its
e_rno=ERR[AR,CH['sans_kd']]; e_rkd=ERR[AR,CH['kd']]
SYS={'production_rang0':e_prod,'avg70_kd_reglage_actuel':e_S1,'lin_sans_kd_rerelge_par_pli':lin_no,'lin_kd_tranches_kd_rerelge_par_pli':lin_kd,
     'rr_sans_kd_tous_clips':e_rno,'rr_kd_tranches_kd_sinon_prod':np.where(G,e_rkd,e_prod),'rr_kd_tranches_kd_sinon_rr_sans_kd':np.where(G,e_rkd,e_rno),
     'rr_kd_tous_clips_RTF_1p23':e_rkd,'oracle16':e_orac}
def bclip(sel,seed):
    IG=np.where(sel&GEN)[0]; IR=np.where(sel&~GEN)[0]; rg=np.random.default_rng(seed)
    BG=IG[rg.integers(0,len(IG),(A.boot,len(IG)))]; BR=IR[rg.integers(0,len(IR),(A.boot,len(IR)))]
    return lambda e:(W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def bclus(sel,seed):
    rg=np.random.default_rng(seed); parts=[]
    for gm in (GEN,~GEN):
        ug=np.unique(GRP[sel&gm]); parts.append([np.where(sel&gm&(GRP==u))[0] for u in ug])
    S_=[]
    for b in range(A.boot):
        ig=np.concatenate([parts[0][j] for j in rg.integers(0,len(parts[0]),len(parts[0]))]); ir=np.concatenate([parts[1][j] for j in rg.integers(0,len(parts[1]),len(parts[1]))]); S_.append((ig,ir))
    def f(e): return np.array([(W[ig]*e[ig]).sum()/W[ig].sum()+0.5*(W[ir]*e[ir]).sum()/W[ir].sum() for ig,ir in S_])
    return f
def stat(e1,e0,bf):
    d=bf(e1)-bf(e0); return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
BF={nm:(bclip(m,A.seed+1),bclus(m,A.seed+2)) for nm,m in (('test_2590',EVAL),('tous_3590',ALL))}
RES={}; TAB=[]
for n,e in SYS.items():
    R=dict(test_2590=comp(e,EVAL),tous_3590=comp(e,ALL),reglage_1000=comp(e,TUNE))
    if n not in ('avg70_kd_reglage_actuel','oracle16'):
        for nm,m in (('test_2590',EVAL),('tous_3590',ALL)):
            bc,bg=BF[nm]
            R['vs_avg70_kd_'+nm]=dict(delta=r5(comp(e,m)['composite']-comp(e_S1,m)['composite']),clips=stat(e,e_S1,bc),groupes=stat(e,e_S1,bg),
                ameliores_pct=round(100*float((e<e_S1-1e-12)[m].mean()),1),degrades_pct=round(100*float((e>e_S1+1e-12)[m].mean()),1))
    RES[n]=R
    v=R.get('vs_avg70_kd_test_2590',{}); w_=R.get('vs_avg70_kd_tous_3590',{})
    TAB.append([n,R['test_2590']['composite'],R['tous_3590']['composite'],v.get('delta',''),v.get('clips',{}).get('ic95',''),v.get('groupes',{}).get('ic95',''),w_.get('delta',''),w_.get('clips',{}).get('ic95',''),w_.get('groupes',{}).get('ic95','')])
    print('TAB',json.dumps(TAB[-1],ensure_ascii=False),flush=True)
IMPS={k:sorted(zip(NAMES_KD if k=='kd' else NAMES_NO,(v/v.sum()).round(4).tolist()),key=lambda t:-t[1]) for k,v in IMP.items()}
for k,v in IMPS.items(): print('IMPORTANCE',k,v[:10],flush=True)
json.dump(dict(clips=N,folds=A.folds,seeds=A.seeds,groupes_general=len(set(GRP[GEN])),groupes_religieux=len(set(GRP[~GEN])),part_audio_kd=r5(DU[G].sum()/DU.sum()),
    reglages_lineaires=dict(sans_kd=cfg_no,kd=cfg_kd),iterations=ITS,importance=IMPS,systemes=RES),open(A.out,'w'),indent=1,ensure_ascii=False,default=str)
pickle.dump(dict(ids=[c['id'] for c in CL],choix=CH,gate=G),open(A.out.replace('.json','_oof.pkl'),'wb'))
with open(A.out.replace('.json','.csv'),'w') as f:
    f.write('systeme;test_2590;tous_3590;delta_test_vs_avg70kd;ic95_clips;ic95_groupes;delta_tous;ic95_clips_tous;ic95_groupes_tous'+chr(10))
    for r in TAB: f.write(';'.join(str(x) for x in r)+chr(10))
log('FIN_RERANK')
