# Analyse des sondes lineaires : fiabilite des alignements, precision tonale, erreurs de ton du top 1 CTC+KenLM,
# discrimination top 1 / variantes du N-best, complementarite avec CTC+KenLM, reclassement.
# Choix de la couche sur l'ensemble de reglage uniquement (validation croisee par locuteur / chapitre).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='4'
import sys, json, pickle, math, random, csv, argparse, collections, time
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
S='/workspace/zindi'; sys.path.insert(0,S+'/official'); sys.path.insert(0,S+'/scripts')
from score import tokens, _distance, _base_tone
from probe_lib import LAYERS, tone_class, TNAMES, align
from rapidfuzz.distance import Levenshtein as LV
ap=argparse.ArgumentParser()
ap.add_argument('--split',required=True); ap.add_argument('--val',required=True); ap.add_argument('--probes',required=True)
ap.add_argument('--nb',default=S+'/diag_wnb/nb_all.pkl'); ap.add_argument('--c1b',default=S+'/lm/val_logprobs_c1b.pkl')
ap.add_argument('--out',required=True); ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--folds',type=int,default=5)
A=ap.parse_args(); t00=time.time(); C=5
def r5(v): return None if v is None or (isinstance(v,float) and math.isnan(v)) else round(float(v),5)
def r1(v): return None if v is None or (isinstance(v,float) and math.isnan(v)) else round(float(v),1)
def pct(m): return r1(100*float(np.mean(m))) if len(m) else None
VM=pickle.load(open(A.val+'_meta.pkl','rb')); ITEMS=VM['items']
PR=pickle.load(open(A.probes,'rb')); KEYS=PR['keys']
NBI={x['id']:x for x in pickle.load(open(A.nb,'rb'))['items']}
SPL=json.load(open(A.split)); VAL={c['id']:c for c in SPL['val']}
voc=json.load(open(S+'/scripts/vocab_b1.json'))['symbols']
def rows(f): return list(csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')))
CTX=collections.defaultdict(collections.Counter); BASE=collections.defaultdict(collections.Counter); GL=collections.Counter()
def ctxkey(bt,k): return (bt[k-1][0] if k>0 else '<s>', bt[k][0], bt[k+1][0] if k+1<len(bt) else '</s>')
for ref in [r['transcription'] or '' for r in rows('Train_reliable') if r['recommended_validation']!='1']+[r['transcription'] or '' for r in rows('Train_religious') if r['book']!='JDG']:
    bt=[_base_tone(x) for x in tokens(ref,False)]
    for k,(b,d) in enumerate(bt):
        c=tone_class(d); CTX[ctxkey(bt,k)][c]+=1; BASE[b][c]+=1; GL[c]+=1
GLP=np.log((np.array([GL[i] for i in range(C)],float)+1)/(sum(GL.values())+C))
def minority(bt,k,c):
    cnt=CTX.get(ctxkey(bt,k)); n=sum(cnt.values()) if cnt else 0
    if n<5: return -1
    return int(cnt[c]<max(cnt.values()))
LPB={}
def lpb(b):
    if b not in LPB:
        cnt=BASE.get(b,{}); n=sum(cnt.values()) if cnt else 0
        LPB[b]=np.log((np.array([cnt.get(i,0) for i in range(C)],float)+1.0)/(n+C))
    return LPB[b]
def bpairs(a,b): return [(i,j) for op in LV.opcodes(a,b) if op.tag=='equal' for i,j in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end))]
# ---------- 1. fiabilite des alignements (W2V-BERT vs CTC 1B, meme texte sans tons) ----------
C1={x['id']:x['lp'] for x in pickle.load(open(A.c1b,'rb'))['items']} if A.c1b and os.path.exists(A.c1b) else {}
nref=max([c['ref_off']+len(c['ref_st']['cls']) for c in ITEMS]+[0]); IOU=np.full(nref,np.nan)
dA=[];dB=[];sA=[];dAs=[];ivr=[];nt=0;nf=0
for c in ITEMS:
    if not c.get('ref_seg') or c['id'] not in C1: continue
    nt+=1; r=align(torch.log_softmax(torch.from_numpy(C1[c['id']].astype(np.float32)),-1),c['ref_st'])
    if not r: nf+=1; continue
    sh=int(np.median([x-y for x,y in zip(c['ref_seg'][0],r[0])]))
    for k,(a0,b0,a1,b1) in enumerate(zip(c['ref_seg'][0],c['ref_seg'][1],r[0],r[1])):
        dA.append(abs(a0-a1)); dB.append(abs(b0-b1)); sA.append(a0-a1); dAs.append(abs(a0-a1-sh))
        ivr.append(max(0,min(b0,b1)-max(a0,a1))/max(1,max(b0,b1)-min(a0,a1)))
        a1s=a1+sh; b1s=b1+sh; IOU[c['ref_off']+k]=max(0,min(b0,b1s)-max(a0,a1s))/max(1,max(b0,b1s)-min(a0,a1s))
dA=np.array(dA); dB=np.array(dB); sA=np.array(sA); dAs=np.array(dAs); ivr=np.array(ivr); iv=IOU[~np.isnan(IOU)]
ST=VM['stats']
ALIGN=dict(echecs_alignement_w2v_reference=ST['echec_ref'],echecs_alignement_w2v_top1=ST.get('echec_top'),clips=ST['clips'],decoupage_different_du_officiel=ST['decoupage_different'],
    controle_logits_ctc_argmax_pct=ST['controle_argmax'],clips_compares_c1b=nt,echecs_c1b=nf,syllabes_comparees=int(len(dA)),
    debut_ecart_median_trames=r1(np.median(dA)) if len(dA) else None,debut_ecart_le_1_trame_pct=pct(dA<=1),debut_ecart_le_2_trames_pct=pct(dA<=2),
    fin_ecart_le_2_trames_pct=pct(dB<=2),iou_moyen_brut=r5(ivr.mean()) if len(ivr) else None,iou_ge_0p5_brut_pct=pct(ivr>=0.5),
    debut_ecart_signe_median_trames=r1(np.median(sA)) if len(sA) else None,debut_ecart_signe_p10_p90=[r1(np.percentile(sA,10)),r1(np.percentile(sA,90))] if len(sA) else None,
    apres_decalage_par_clip_debut_ecart_le_1_pct=pct(dAs<=1),apres_decalage_par_clip_debut_ecart_le_2_pct=pct(dAs<=2),
    iou_moyen=r5(iv.mean()) if len(iv) else None,iou_ge_0p5_pct=pct(iv>=0.5),
    note='1 trame = 20 ms ; iou_moyen et le partage fiable/moins fiable utilisent les segments CTC 1B decales du decalage median du clip')
# ---------- 2. precision tonale sur les syllabes de reference (test) ----------
RR=[];RY=[];RM=[];RG=[];RB=[]
for c in ITEMS:
    if c['split']!='test' or not c.get('ref_seg'): continue
    bt=[_base_tone(x) for x in tokens(c['ref'],False)]; assert len(bt)==len(c['ref_st']['cls'])
    for k,(b,d) in enumerate(bt):
        cl=tone_class(d); RR.append(c['ref_off']+k); RY.append(cl); RM.append(minority(bt,k,cl)); RG.append(c['group']=='general'); RB.append(b)
RR=np.array(RR,int); RY=np.array(RY,int); RM=np.array(RM); RG=np.array(RG,bool)
def tone_metrics(Pm,y,mn,iou):
    pred=Pm.argmax(1); o=dict(syllabes=int(len(y)),precision=pct(pred==y)); f1=[]; pc={}
    for k in range(C):
        sup=int((y==k).sum())
        if not sup: continue
        tp=int(((pred==k)&(y==k)).sum()); pp=int((pred==k).sum()); r=tp/sup; p=tp/pp if pp else 0.0
        pc[TNAMES[k]]=dict(support=sup,rappel=r1(100*r),precision=r1(100*p))
        if sup>=20: f1.append(2*p*r/(p+r) if p+r>0 else 0.0)
    o['macro_f1']=r1(100*np.mean(f1)) if f1 else None; o['par_classe']=pc
    o['ton_minoritaire_precision']=pct((pred==y)[mn==1]); o['ton_majoritaire_precision']=pct((pred==y)[mn==0]); o['syllabes_ton_minoritaire']=int((mn==1).sum())
    o['nll']=r5(-np.log(np.clip(Pm[np.arange(len(y)),y],1e-9,1)).mean()) if len(y) else None
    cm=np.zeros((C,C),int); np.add.at(cm,(y,pred),1); o['confusions_ref_x_pred']=cm.tolist()
    o['precision_alignement_fiable_iou_ge_0p5']=pct((pred==y)[iou>=0.5]); o['precision_alignement_moins_fiable']=pct((pred==y)[iou<0.5])
    return o
PRB=np.exp(np.stack([lpb(b) for b in RB])) if len(RB) else np.zeros((0,C))
TONE={'reference_a_priori_ton_par_syllabe':tone_metrics(PRB,RY,RM,IOU[RR]),'reference_ton_le_plus_frequent':tone_metrics(np.tile(np.exp(GLP),(len(RY),1)),RY,RM,IOU[RR])}
for k in KEYS: TONE[k]=tone_metrics(PR['ref'][k][RR],RY,RM,IOU[RR])
# ---------- table des clips et des hypotheses (production : faisceau 32, 16 hyp. distinctes) ----------
CL=[]; FE=collections.defaultdict(list); EH=[];ER=[];ECT=[];ECA=[];EB=[]; g=0
XR=[];XRc=[];XT=[];XM=[];XB=[];XS=[]
for c in ITEMS:
    R=tokens(c['ref'],False)
    if not R or c['id'] not in NBI: continue
    H=[h for h in NBI[c['id']]['hyps'] if h.get('rank32',-1)>=0]; texts=[h['text'] for h in H]; toks=[tokens(t,False) for t in texts]
    p0=[h['rank32'] for h in H].index(0); assert texts[p0]==c['top'], c['id']
    has=bool(c.get('top_seg')); tb=[_base_tone(x) for x in toks[p0]]
    if has: assert len(tb)==len(c['top_st']['cls'])
    cl=dict(id=c['id'],gen=c['group']=='general',split=c['split'],unit=VAL[c['id']]['unit'],w=math.sqrt(len(R)),toks=toks,p0=p0,g0=g,has=has)
    FE['err']+=[_distance(R,t)/len(R) for t in toks]
    for kk,src in (('ctc','ctc'),('lm','lmU'),('nw','nw'),('comb32','comb32')): FE[kk]+=[float(h[src]) for h in H]
    if has:
        for j,tj in enumerate(toks):
            if j==p0: continue
            ab=[_base_tone(x) for x in tj]
            for i,k in bpairs([b for b,_ in tb],[b for b,_ in ab]):
                ct=tone_class(tb[i][1]); ca=tone_class(ab[k][1])
                if ct!=ca: EH.append(g+j); ER.append(c['top_off']+i); ECT.append(ct); ECA.append(ca); EB.append(tb[i][0])
        rb=[_base_tone(x) for x in R]
        for i,k in bpairs([b for b,_ in rb],[b for b,_ in tb]):
            r_=tone_class(rb[i][1]); t_=tone_class(tb[k][1])
            XR.append(c['top_off']+k); XRc.append(r_); XT.append(t_); XM.append(minority(rb,i,r_)); XB.append(tb[k][0]); XS.append(c['split'])
    g+=len(H); CL.append(cl)
NH=g; FLAT={k:np.array(v,float) for k,v in FE.items()}
EH=np.array(EH,int); ER=np.array(ER,int); ECT=np.array(ECT,int); ECA=np.array(ECA,int)
def flat_feat(LP): return np.bincount(EH,weights=LP[np.arange(len(EH)),ECA]-LP[np.arange(len(EH)),ECT],minlength=NH) if len(EH) else np.zeros(NH)
LPBE=np.stack([lpb(b) for b in EB]) if EB else np.zeros((0,C))
FLAT['prior_base']=flat_feat(LPBE); FLAT['prior_global']=flat_feat(np.tile(GLP,(len(EH),1)))
for k in KEYS: FLAT[k]=flat_feat(np.log(np.clip(PR['top'][k][ER],1e-6,1)) if len(EH) else np.zeros((0,C)))
N=len(CL); K=max(len(c['toks']) for c in CL); IDX=np.full((N,K),-1,int)
for i,c in enumerate(CL): IDX[i,:len(c['toks'])]=c['g0']+np.arange(len(c['toks']))
P=IDX>=0; AR=np.arange(N)
def mat(f): M=np.full((N,K),np.nan); M[P]=f[IDX[P]]; return M
ERR=mat(FLAT['err']); F_={k:mat(v) for k,v in FLAT.items() if k!='err'}
GEN=np.array([c['gen'] for c in CL]); Wt=np.array([c['w'] for c in CL]); P0=np.array([c['p0'] for c in CL]); HAS=np.array([c['has'] for c in CL])
TUNE=np.array([c['split']=='tune' for c in CL]); EVAL=np.array([c['split']=='test' for c in CL])
rg=random.Random(A.seed); units=sorted(set(c['unit'] for c in CL if c['split']=='tune')); rg.shuffle(units); UF={u:i%A.folds for i,u in enumerate(units)}
FOLD=np.array([UF.get(c['unit'],-1) for c in CL])
def comp(e,sel):
    o={}
    for gname,gm in (('general',GEN),('religieux',~GEN)):
        m=sel&gm; o[gname]=r5((Wt[m]*e[m]).sum()/Wt[m].sum()) if m.any() else None
    o['composite']=r5((o['general'] or 0)+0.5*(o['religieux'] or 0)); return o
def compv(EV,sel):
    gg=sel&GEN; rr=sel&~GEN; out=np.zeros(EV.shape[0])
    if gg.any(): out+=(EV[:,gg]*Wt[gg]).sum(1)/Wt[gg].sum()
    if rr.any(): out+=0.5*(EV[:,rr]*Wt[rr]).sum(1)/Wt[rr].sum()
    return out
def pick(Sc): return np.where(P,np.nan_to_num(Sc,nan=-1e18),-np.inf).argmax(1)
brng=np.random.default_rng(A.seed); IG=np.where(EVAL&GEN)[0]; IRl=np.where(EVAL&~GEN)[0]
BG=IG[brng.integers(0,len(IG),(A.boot,len(IG)))] if len(IG) else None; BR=IRl[brng.integers(0,len(IRl),(A.boot,len(IRl)))] if len(IRl) else None
def bcomp(e):
    o=np.zeros(A.boot)
    if BG is not None: o+=(Wt[BG]*e[BG]).sum(1)/Wt[BG].sum(1)
    if BR is not None: o+=0.5*(Wt[BR]*e[BR]).sum(1)/Wt[BR].sum(1)
    return o
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0); return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
UNIT=np.array([c['unit'] for c in CL]); GU=sorted(set(UNIT[EVAL&GEN])); RU=sorted(set(UNIT[EVAL&~GEN]))
UI={u:np.where(EVAL&(UNIT==u))[0] for u in GU+RU}; crng=np.random.default_rng(A.seed+7)
CG=crng.integers(0,len(GU),(A.boot,len(GU))) if GU else None; CR=crng.integers(0,len(RU),(A.boot,len(RU))) if RU else None
def bcl(e1,e0):
    # bootstrap par grappes : locuteurs (general) et chapitres (religieux) tires avec remise
    d=e1-e0; o=np.zeros(A.boot)
    def part(units,draws):
        sw=np.array([Wt[UI[u]].sum() for u in units]); sd=np.array([(Wt[UI[u]]*d[UI[u]]).sum() for u in units]); return sd[draws].sum(1)/sw[draws].sum(1)
    if CG is not None: o+=part(GU,CG)
    if CR is not None: o+=0.5*part(RU,CR)
    return dict(delta_moy=r5(o.mean()),ic95=[r5(np.percentile(o,2.5)),r5(np.percentile(o,97.5))],p_aucun_gain=round(float((o>=0).mean()),4),grappes=[len(GU),len(RU)])
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]; LAM=[0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0,5.0]
def build(c):
    Sc=F_['comb32'].copy() if c.get('beam') else F_['ctc']+c['a']*F_['lm']+c['b']*F_['nw']
    for f,l in c['feat']: Sc=Sc+l*F_[f]
    return Sc
def fam_ctrl(): return [{'a':a,'b':b,'feat':[]} for a,b in AB]+[{'beam':1,'feat':[]}]
def fam_one(f): return [{'a':a,'b':b,'feat':[(f,l)]} for a,b in AB for l in LAM]+[{'beam':1,'feat':[(f,l)]} for l in LAM]
def fam_two(f): return [{'beam':1,'feat':[('prior_base',l1),(f,l2)]} for l1 in [0.0]+LAM for l2 in LAM]
def evalc(cfgs): IX=np.stack([pick(build(c)) for c in cfgs]); return IX,ERR[AR[None,:],IX]
def fit(cfgs):
    IX,EV=evalc(cfgs); b=int(np.argmin(compv(EV,TUNE))); return EV[b],IX[b],cfgs[b]
def cv(cfgs):
    IX,EV=evalc(cfgs); oe=np.full(N,np.nan)
    for f in range(A.folds):
        tr=TUNE&(FOLD!=f); te=TUNE&(FOLD==f)
        if not tr.any() or not te.any(): continue
        b=int(np.argmin(compv(EV,tr))); oe[te]=EV[b,te]
    m=TUNE&~np.isnan(oe); return comp(np.nan_to_num(oe),m)['composite']
e_prod=ERR[AR,P0]; r0=comp(e_prod,EVAL)['composite']
oracle=np.where(P,ERR,np.inf).min(1); oc=comp(oracle,EVAL)['composite']
SELC=dict(production_reglage=comp(e_prod,TUNE)['composite'],controle=cv(fam_ctrl()),prior_base=cv(fam_one('prior_base')),cles={k:cv(fam_one(k)) for k in KEYS})
SRCS=sorted(set(PR['info'][k]['source'] for k in KEYS))
SELC['retenue_par_source']={s:min([k for k in KEYS if PR['info'][k]['source']==s],key=lambda k:SELC['cles'][k]) for s in SRCS}
SELC['retenue']=min(KEYS,key=lambda k:SELC['cles'][k])
ctl=fit(fam_ctrl()); pri=fit(fam_one('prior_base'))
def res(meth,name):
    oe,oi,cf=meth; rc=comp(oe,EVAL)
    return dict(methode=name,score=rc,delta_vs_production=r5(rc['composite']-r0),bootstrap_vs_production=boot(oe,e_prod),bootstrap_vs_controle=boot(oe,ctl[0]),bootstrap_vs_prior=boot(oe,pri[0]),
        bootstrap_grappes_vs_production=bcl(oe,e_prod),bootstrap_grappes_vs_controle=bcl(oe,ctl[0]),
        config=cf,choix_different_pct=pct((oi!=P0)[EVAL]),part_ecart_oracle_pct=r1(100*(r0-rc['composite'])/(r0-oc)) if r0>oc else None)
RECL={'controle_ctc_kenlm_reregle':res(ctl,'controle'),'plus_prior_ton_par_syllabe':res(pri,'prior')}
ONE={}; TWO={}
for k in KEYS:
    ONE[k]=fit(fam_one(k)); TWO[k]=fit(fam_two(k))
    RECL['plus_'+k]=res(ONE[k],'plus_'+k); RECL['plus_prior_et_'+k]=res(TWO[k],'plus_prior_et_'+k)
RECL['_reference']=dict(production=comp(e_prod,EVAL),oracle16=comp(oracle,EVAL),ecart_oracle=r5(r0-oc),clips_test=int(EVAL.sum()),clips_reglage=int(TUNE.sum()),clips_avec_alignement_top1_pct=pct(HAS[EVAL]))
def rankavg(v):
    o=np.argsort(v,kind='mergesort'); vs=v[o]; r=np.empty(len(v)); i=0
    while i<len(v):
        j=i
        while j+1<len(v) and vs[j+1]==vs[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0; i=j+1
    return r
def disc(Sc):
    pc=0.0; pt=0; cs=[]; cl=[]; sp=[]
    for i in np.where(EVAL)[0]:
        js=np.where(P[i])[0]
        if len(js)<2: continue
        e=ERR[i,js]; s=Sc[i,js]
        if np.all(e==e[0]): continue
        de=e[:,None]-e[None,:]; ds=s[:,None]-s[None,:]; m=de<0
        pt+=int(m.sum()); pc+=float((ds[m]>0).sum()+0.5*(ds[m]==0).sum()); cs.append(s-s.max()); cl.append(e==e.min())
        if len(js)>=3:
            ra=rankavg(s); rb=rankavg(-e)
            if ra.std()>0 and rb.std()>0: sp.append(np.corrcoef(ra,rb)[0,1])
    if not cs: return {}
    s=np.concatenate(cs); l=np.concatenate(cl).astype(float); n1=l.sum(); n0=len(l)-n1
    rk=rankavg(s); au=(rk[l==1].sum()+n1-n1*(n1+1)/2)/(n1*n0) if n1 and n0 else None
    o=np.argsort(-s,kind='mergesort'); lo=l[o]; prec=np.cumsum(lo)/np.arange(1,len(lo)+1); apr=(prec*lo).sum()/n1 if n1 else None
    return dict(auc_paires_intra_clip=r5(pc/pt) if pt else None,roc_auc_meilleure_hyp=r5(au),pr_auc_meilleure_hyp=r5(apr),taux_positifs=r5(n1/len(l)),spearman_score_moins_erreur=r5(np.mean(sp)) if sp else None)
DISC={'ctc_exact':disc(F_['ctc']),'kenlm':disc(F_['lm']),'fusion_faisceau_production':disc(F_['comb32']),'controle_reregle':disc(build(ctl[2])),'prior_ton_par_syllabe':disc(F_['prior_base'])}
for k in KEYS: DISC[k+'_seule']=disc(F_[k]); DISC['fusion_plus_'+k]=disc(build(ONE[k][2]))
# ---------- 3. erreurs de ton du top 1 (syllabes appariees a la reference sur la base, test) ----------
XR=np.array(XR,int); XRc=np.array(XRc,int); XT=np.array(XT,int); XM=np.array(XM); XS=np.array(XS); XE=XS=='test'
XR,XRc,XT,XM=XR[XE],XRc[XE],XT[XE],XM[XE]; XB=[b for b,e in zip(XB,XE) if e]
def corr_metrics(Pm):
    LP=np.log(np.clip(Pm,1e-9,1)); ar=np.arange(len(XRc)); err=XRc!=XT; am=Pm.argmax(1); pw=LP[ar,XRc]>LP[ar,XT]
    o=dict(syllabes_appariees=int(len(XRc)),erreurs_ton_top1=int(err.sum()),
        erreur_sonde_prefere_ton_reference_pct=pct(pw[err]),erreur_sonde_argmax_ton_reference_pct=pct((am==XRc)[err]),erreur_sonde_argmax_ton_top1_pct=pct((am==XT)[err]),
        erreur_ref_minoritaire_sonde_prefere_reference_pct=pct(pw[err&(XM==1)]),erreurs_ref_minoritaire=int((err&(XM==1)).sum()),
        erreur_ref_majoritaire_sonde_prefere_reference_pct=pct(pw[err&(XM==0)]),
        correct_sonde_argmax_autre_ton_pct=pct((am!=XT)[~err]),correct_sonde_prefere_un_autre_ton_au_top1_pct=pct((LP.max(1)>LP[ar,XT]+1e-12)[~err]))
    return o
CORR={'reference_a_priori_ton_par_syllabe':corr_metrics(np.exp(np.stack([lpb(b) for b in XB])) if XB else np.zeros((0,C)))}
for k in KEYS: CORR[k]=corr_metrics(PR['top'][k][XR])
# ---------- 4. paires top 1 / variante (production, test) ----------
PL=collections.defaultdict(list)
for i in np.where(EVAL)[0]:
    c=CL[i]; p=c['p0']; tp=c['toks'][p]; btp=[_base_tone(x) for x in tp]
    for j,tj in enumerate(c['toks']):
        if j==p or ERR[i,j]==ERR[i,p]: continue
        jb=ERR[i,j]<ERR[i,p]; nd=LV.distance(tp,tj); cat='3+'; mn=-1
        if nd==1:
            ops=[op for op in LV.opcodes(tp,tj) if op.tag!='equal']; op=ops[0]
            if op.tag=='replace' and _base_tone(tp[op.src_start])[0]==_base_tone(tj[op.dest_start])[0]:
                cat='1_ton'; good=tone_class(_base_tone(tj[op.dest_start] if jb else tp[op.src_start])[1]); mn=minority(btp,op.src_start,good)
            else: cat='1_autre'
        elif nd==2: cat='2'
        PL['i'].append(i); PL['j'].append(j); PL['c'].append(cat); PL['m'].append(mn); PL['b'].append(jb)
PI=np.array(PL['i'],int); PJ=np.array(PL['j'],int); PC=np.array(PL['c']); PMN=np.array(PL['m'],int); PJB=np.array(PL['b'],bool)
CATS={'toutes':np.ones(len(PI),bool),'1_ton':PC=='1_ton','1_ton_bonne_minoritaire':(PC=='1_ton')&(PMN==1),'1_ton_bonne_majoritaire':(PC=='1_ton')&(PMN==0),'1_autre':PC=='1_autre','2':PC=='2','3+':PC=='3+'}
def pdiff(Sc): return Sc[PI,PJ]-Sc[PI,P0[PI]]
def pairacc(Sc):
    d=pdiff(Sc); ok=np.where(d==0,0.5,((d>0)==PJB).astype(float)); return {nm:dict(n=int(m.sum()),bon_choix_pct=pct(ok[m])) for nm,m in CATS.items()}
SC_CTL=build(ctl[2]); dctl=pdiff(SC_CTL); ctl_ok=np.where(dctl==0,False,(dctl>0)==PJB)
def complement(Sc):
    d=pdiff(Sc); nz=d!=0; ok=(d>0)==PJB; o=dict(paires_avec_signal_pct=pct(nz),bon_choix_si_signal_pct=pct(ok[nz]),
        bon_choix_si_controle_se_trompe_pct=pct(ok[nz&~ctl_ok]),bon_choix_si_controle_a_raison_pct=pct(ok[nz&ctl_ok]),paires_controle_se_trompe_avec_signal=int((nz&~ctl_ok).sum()))
    t1=nz&(PC=='1_ton'); o['1_ton_bon_choix_si_controle_se_trompe_pct']=pct(ok[t1&~ctl_ok]); o['1_ton_bon_choix_si_controle_a_raison_pct']=pct(ok[t1&ctl_ok])
    return o
PAIRS={'ctc_exact':pairacc(F_['ctc']),'kenlm':pairacc(F_['lm']),'fusion_faisceau_production':pairacc(F_['comb32']),'controle_reregle':pairacc(SC_CTL),'prior_ton_par_syllabe_seul':pairacc(F_['prior_base'])}
COMPL={'prior_ton_par_syllabe':complement(F_['prior_base'])}
for k in KEYS: PAIRS[k+'_seule']=pairacc(F_[k]); PAIRS['fusion_plus_'+k]=pairacc(build(ONE[k][2])); COMPL[k]=complement(F_[k])
# ---------- 5. apport discriminant au-dela de CTC+KenLM : regression logistique sur les paires ----------
def pairs_split(mask):
    ii=[];jj=[];yy=[]
    for i in np.where(mask)[0]:
        p=P0[i]
        for j in range(len(CL[i]['toks'])):
            if j!=p and ERR[i,j]!=ERR[i,p]: ii.append(i); jj.append(j); yy.append(ERR[i,j]<ERR[i,p])
    return np.array(ii,int),np.array(jj,int),np.array(yy,float)
TI,TJ,TY=pairs_split(TUNE); EI,EJ,EY=pairs_split(EVAL)
def fx(ii,jj,names): return np.stack([F_[n][ii,jj]-F_[n][ii,P0[ii]] for n in names],1)
def fit_logit(X,y,wd=1e-4):
    Xt=torch.tensor(X,dtype=torch.float64); yt=torch.tensor(y,dtype=torch.float64)
    w=torch.zeros(X.shape[1],dtype=torch.float64,requires_grad=True); b=torch.zeros(1,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w,b],lr=1,max_iter=300,line_search_fn='strong_wolfe')
    def cl(): opt.zero_grad(); l=F.binary_cross_entropy_with_logits(Xt@w+b,yt)+wd*(w*w).sum(); l.backward(); return l
    opt.step(cl); return w.detach().numpy(),float(b.detach())
def auc(s,y):
    o=np.argsort(s,kind='mergesort'); r=np.empty(len(s)); r[o]=np.arange(len(s)); n1=y.sum(); n0=len(y)-n1
    return float((r[y==1].sum()-n1*(n1-1)/2)/(n1*n0)) if n1 and n0 else None
LOG={}
if len(TY) and len(EY) and 0<TY.mean()<1:
    def model(names):
        Xt=fx(TI,TJ,names); mu=Xt.mean(0); sd=Xt.std(0)+1e-9; w,b=fit_logit((Xt-mu)/sd,TY)
        s=((fx(EI,EJ,names)-mu)/sd)@w+b; pl=np.logaddexp(0,-s)*EY+np.logaddexp(0,s)*(1-EY)
        return s,pl,dict(variables=names,logloss_test=r5(pl.mean()),auc_test=r5(auc(s,EY)),precision_test_pct=pct((s>0)==(EY>0.5)))
    base=['ctc','lm','nw','comb32']; sb,lb,LOG['ctc_kenlm']=model(base); sp,lp_,LOG['ctc_kenlm_prior']=model(base+['prior_base'])
    cid=EI; uc=np.unique(cid); pos={u:np.where(cid==u)[0] for u in uc}; br2=np.random.default_rng(A.seed)
    def bdl(l1,l0):
        s1=np.array([l1[pos[u]].sum() for u in uc]); s0=np.array([l0[pos[u]].sum() for u in uc]); nn=np.array([len(pos[u]) for u in uc]); d=[]
        for _ in range(A.boot):
            z=br2.integers(0,len(uc),len(uc)); d.append((s1[z].sum()-s0[z].sum())/nn[z].sum())
        d=np.array(d); return dict(delta_logloss=r5((l1-l0).mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))])
    LOG['prior_vs_ctc_kenlm']=bdl(lp_,lb)
    for k in KEYS:
        s,l,inf=model(base+['prior_base',k]); inf['vs_ctc_kenlm_prior']=bdl(l,lp_); LOG[k]=inf
# ---------- tableau par couche ----------
TAB=[]
for k in KEYS:
    i=PR['info'][k]; t=TONE[k]; co=CORR[k]; rc=RECL['plus_'+k]; lg=LOG.get(k,{}).get('vs_ctc_kenlm_prior',{})
    TAB.append([k,i['source'],i['couche'],t['precision'],t['macro_f1'],t['ton_minoritaire_precision'],co['erreur_sonde_prefere_ton_reference_pct'],co['erreur_ref_minoritaire_sonde_prefere_reference_pct'],
        co['correct_sonde_argmax_autre_ton_pct'],PAIRS[k+'_seule']['1_ton']['bon_choix_pct'],COMPL[k]['bon_choix_si_controle_se_trompe_pct'],SELC['cles'][k],rc['score']['composite'],
        rc['bootstrap_vs_controle']['delta_moy'],rc['bootstrap_vs_controle']['ic95'][0],rc['bootstrap_vs_controle']['ic95'][1],lg.get('delta_logloss'),(lg.get('ic95') or [None,None])[0],(lg.get('ic95') or [None,None])[1]])
OUT=dict(split=SPL['summary'],alignement=ALIGN,choix_couche_sur_reglage=SELC,precision_tonale_test=TONE,erreurs_ton_top1_test=CORR,paires_test=PAIRS,complementarite_test=COMPL,
    regression_logistique_paires=LOG,reclassement_test=RECL,discrimination_test=DISC,sondes={k:PR['info'][k] for k in KEYS},duree_s=round(time.time()-t00))
json.dump(OUT,open(A.out,'w'),ensure_ascii=False,indent=1,default=lambda o:o.item() if hasattr(o,'item') else str(o))
HDR='cle;source;couche;precision;macro_f1;ton_minoritaire;err_top1_prefere_ref;err_top1_ref_minoritaire_prefere_ref;fausse_alerte_si_top1_correct;paires_1ton_seule;bon_si_controle_se_trompe;cv_reglage;test_composite;delta_vs_controle;ic_bas;ic_haut;delta_logloss_vs_prior;ll_ic_bas;ll_ic_haut'
with open(A.out.replace('.json','.csv'),'w') as f:
    f.write(HDR+chr(10))
    for r in TAB: f.write(';'.join(str(v) for v in r)+chr(10))
print('ALIGN',json.dumps(ALIGN)); print('SELECTION',json.dumps(SELC))
print('HDR',HDR)
for r in TAB: print('COUCHE',r)
for k in ('reference_a_priori_ton_par_syllabe','reference_ton_le_plus_frequent'): print('TONE_REF',k,json.dumps({z:TONE[k][z] for z in ('precision','macro_f1','ton_minoritaire_precision')}))
print('CORR_PRIOR',json.dumps(CORR['reference_a_priori_ton_par_syllabe']))
for nm in ('controle_ctc_kenlm_reregle','plus_prior_ton_par_syllabe','_reference'): print('RECL',nm,json.dumps(RECL[nm]))
print('LOG',json.dumps({k:v for k,v in LOG.items() if k in ('ctc_kenlm','ctc_kenlm_prior','prior_vs_ctc_kenlm')}))
for k,v in DISC.items(): print('DISC',k,json.dumps(v))
print('FIN_PROBE_ANALYSE','clips',N,'duree',OUT['duree_s'])
