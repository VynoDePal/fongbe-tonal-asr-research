# FonW2V, sondes tonales, passe 3 : regression logistique multinomiale (5 classes de ton) par encodeur et par couche,
# entrainee sur l'ensemble A (Train_reliable hors validation), regularisation choisie sur l'ensemble de reglage,
# mesuree sur l'ensemble de test (voix et chapitres jamais vus). Bootstrap apparie par locuteur / chapitre.
import os, sys, json, pickle, time, argparse
import numpy as np, torch, torch.nn.functional as F
LAYERS=[4,8,12,16,20,22,23,24]; C=5; TN=['sans_ton','haut','bas','montant','autre']
ap=argparse.ArgumentParser()
ap.add_argument('--val',required=True); ap.add_argument('--train',required=True); ap.add_argument('--encs',required=True)
ap.add_argument('--out',required=True); ap.add_argument('--wd',default='1e-4,1e-3,1e-2'); ap.add_argument('--max-rows',type=int,default=250000)
ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261209)
a=ap.parse_args(); dev=torch.device('cuda',0); torch.backends.cuda.matmul.allow_tf32=False
VALP=a.val.split(','); TRP=a.train.split(','); ENCS=a.encs.split(','); WD=[float(x) for x in a.wd.split(',')]
def log(*x): print(time.strftime('%H:%M:%S'),*x,flush=True)
def load_set(prefixes):
    Y=[];SP=[];G=[];U=[];st=[]
    for p in prefixes:
        m=pickle.load(open(p+'_meta.pkl','rb')); n0=len(Y)
        for it in m['items']:
            if it.get('off') is None: continue
            assert it['off']==len(Y)-n0
            n=it['nsyl']; Y+=list(it['cls']); SP+=[it['split']]*n; G+=[it['group']]*n; U+=[it['unit']]*n
        st.append(dict(seg=m['seg_stats'],enc={k:{kk:v for kk,v in s.items() if kk!='info'} for k,s in m['stats'].items()}))
    return np.array(Y,dtype=np.int64),np.array(SP),np.array(G),np.array(U),st
def feat(prefixes,enc,li):
    out=[]
    for p in prefixes:
        x=np.load(p+'_'+enc+'.npy',mmap_mode='r'); out.append(np.asarray(x[:,li],dtype=np.float32))
    return np.concatenate(out)
Yt,_,_,_,STt=load_set(TRP); Yv,SPv,Gv,Uv,STv=load_set(VALP)
for p in TRP+VALP:
    for e in ENCS: assert os.path.exists(p+'_'+e+'.npy'), p+'_'+e
rng=np.random.default_rng(a.seed); sel=np.arange(len(Yt))
if len(sel)>a.max_rows: sel=np.sort(rng.choice(len(Yt),a.max_rows,replace=False))
prior=np.bincount(Yt[sel],minlength=C)/len(sel)
TU=np.where(SPv=='tune')[0]; TE=np.where(SPv=='test')[0]
log('syllabes entrainement',len(sel),'reglage',len(TU),'test',len(TE),'repartition',np.round(prior,4).tolist())
maj=int(np.argmax(prior))
def metrics(pred,y):
    if len(y)==0: return dict(acc=None,macro_f1=None)
    cm=np.zeros((C,C)); np.add.at(cm,(y,pred),1)
    tp=np.diag(cm); sup=cm.sum(1); pc=cm.sum(0); ok=sup>0
    f1=np.where(ok,2*tp/np.maximum(sup+pc,1),np.nan); rec=np.where(ok,tp/np.maximum(sup,1),np.nan)
    return dict(acc=round(float(tp.sum()/cm.sum()),5),macro_f1=round(float(np.nanmean(f1[ok])),5),
                rappel={TN[c]:(round(float(rec[c]),4) if ok[c] else None) for c in range(C)},support={TN[c]:int(sup[c]) for c in range(C)})
RES=dict(encodeurs=ENCS,couches=LAYERS,syllabes=dict(entrainement=int(len(sel)),reglage=int(len(TU)),test=int(len(TE))),
         base_majoritaire_test=metrics(np.full(len(TE),maj),Yv[TE]),stats_entrainement=STt,stats_validation=STv,par_couche={})
PRED={}
TUy=torch.tensor(Yv[TU],device=dev)
for e in ENCS:
    for li,l in enumerate(LAYERS):
        X=torch.from_numpy(feat(TRP,e,li)[sel]).to(dev); mu=X.mean(0); sd=X.std(0)+1e-5; X=(X-mu)/sd
        V=(torch.from_numpy(feat(VALP,e,li)).to(dev)-mu)/sd; Y=torch.from_numpy(Yt[sel]).to(dev)
        best=None; grid=[]
        for wd in WD:
            W=torch.zeros(X.shape[1],C,device=dev,requires_grad=True)
            b=torch.log(torch.tensor(prior,dtype=torch.float32,device=dev).clamp(min=1e-6)).requires_grad_(True)
            opt=torch.optim.LBFGS([W,b],lr=1,max_iter=300,history_size=20,line_search_fn='strong_wolfe',tolerance_grad=1e-7,tolerance_change=1e-10)
            def clos():
                opt.zero_grad(); loss=F.cross_entropy(X@W+b,Y)+wd*(W*W).sum(); loss.backward(); return loss
            opt.step(clos)
            with torch.no_grad():
                lp=torch.log_softmax(V@W+b,-1)
                nll=float(-lp[TU,TUy].mean()) if len(TU) else float(wd)
                pred=lp.argmax(1).cpu().numpy()
            grid.append(dict(wd=wd,reglage_nll=round(nll,5),reglage_acc=metrics(pred[TU],Yv[TU])['acc']))
            if best is None or nll<best[0]: best=(nll,wd,pred)
        nll,wd,pred=best; PRED[(e,l)]=pred
        r=dict(wd=wd,reglage_nll=round(nll,5),reglage=metrics(pred[TU],Yv[TU]),test=metrics(pred[TE],Yv[TE]),
               test_general=metrics(pred[TE][Gv[TE]=='general'],Yv[TE][Gv[TE]=='general'])['acc'],
               test_religieux=metrics(pred[TE][Gv[TE]=='religieux'],Yv[TE][Gv[TE]=='religieux'])['acc'],grille=grid)
        RES['par_couche']['%s_L%d'%(e,l)]=r
        log('SONDE',e,'L%d'%l,'wd',wd,'reglage_nll %.4f'%nll,'test_acc',r['test']['acc'],'test_macroF1',r['test']['macro_f1'],'gen',r['test_general'],'rel',r['test_religieux'])
        del X,V,Y; torch.cuda.empty_cache()
uid={u:i for i,u in enumerate(sorted(set(Uv[TE])))}; Ut=np.array([uid[u] for u in Uv[TE]]); NU=len(uid)
def cms(pred):
    cm=np.zeros((NU,C,C)); np.add.at(cm,(Ut,Yv[TE],pred[TE]),1); return cm
def stats(S):
    tp=np.diagonal(S,axis1=1,axis2=2); sup=S.sum(2); pc=S.sum(1); ok=sup>0
    acc=tp.sum(1)/S.sum((1,2)); f1=np.where(ok,2*tp/np.maximum(sup+pc,1),np.nan)
    return acc,np.nanmean(f1,axis=1)
def boot(pa,pb):
    if NU==0: return None
    A_=cms(pa); B_=cms(pb); d=np.random.default_rng(a.seed).integers(0,NU,(a.boot,NU))
    aa,fa=stats(A_[d].sum(1)); ab,fb=stats(B_[d].sum(1)); da=ab-aa; df=fb-fa
    return dict(delta_acc_moy=round(float(da.mean()),5),ic95_acc=[round(float(np.percentile(da,2.5)),5),round(float(np.percentile(da,97.5)),5)],p_aucun_gain_acc=round(float((da<=0).mean()),4),
                delta_f1_moy=round(float(df.mean()),5),ic95_f1=[round(float(np.percentile(df,2.5)),5),round(float(np.percentile(df,97.5)),5)],p_aucun_gain_f1=round(float((df<=0).mean()),4))
choix={e:min(LAYERS,key=lambda l:RES['par_couche']['%s_L%d'%(e,l)]['reglage_nll']) for e in ENCS}
RES['couche_choisie_sur_reglage']=choix; RES['unites_test']=NU
if len(ENCS)>=2:
    e0,e1=ENCS[0],ENCS[1]
    RES['comparaison_couches_choisies']=dict(base=e0,nouveau=e1,couches=[choix[e0],choix[e1]],
        base_test=RES['par_couche']['%s_L%d'%(e0,choix[e0])]['test'],nouveau_test=RES['par_couche']['%s_L%d'%(e1,choix[e1])]['test'],
        bootstrap=boot(PRED[(e0,choix[e0])],PRED[(e1,choix[e1])]))
    RES['comparaison_meme_couche']={'L%d'%l:boot(PRED[(e0,l)],PRED[(e1,l)]) for l in LAYERS}
    log('CHOIX',json.dumps(choix)); log('COMPARAISON',json.dumps(RES['comparaison_couches_choisies']['bootstrap']))
    for l in LAYERS: log('MEME_COUCHE','L%d'%l,json.dumps(RES['comparaison_meme_couche']['L%d'%l]))
json.dump(RES,open(a.out,'w'),indent=1,ensure_ascii=False,default=str)
print('FIN_SONDES',a.out,flush=True)
