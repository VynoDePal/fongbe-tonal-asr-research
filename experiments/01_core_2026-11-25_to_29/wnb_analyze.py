# Whisper medium comme evaluateur des N-best W2V-BERT + KenLM : complementarite, pouvoir discriminant, reclassement.
# Aucun entrainement ni modification de checkpoint. Coefficients regles en validation croisee par clip (5 plis)
# ou sur un ensemble de reglage distinct (--tune-from), puis evalues sur des clips independants.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, json, pickle, math, random, csv, argparse, collections, time
import numpy as np
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens, _distance, _base_tone
ap=argparse.ArgumentParser()
ap.add_argument('--nb',required=True); ap.add_argument('--ws',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--tune-from',default=''); ap.add_argument('--folds',type=int,default=5)
ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261129)
A=ap.parse_args(); t00=time.time()
def r5(v): return None if v is None else round(float(v),5)
def r1(v): return None if v is None else round(float(v),1)
NBD=pickle.load(open(A.nb,'rb')); WSD=pickle.load(open(A.ws,'rb')); WS=WSD['scores']
def rows(f): return list(csv.DictReader(open(S+'/data/'+f+'.csv',encoding='utf-8-sig')))
CTX=collections.defaultdict(collections.Counter)
def bases(t): return [_base_tone(x) for x in t]
def ctxkey(bt,k): return (bt[k-1][0] if k>0 else '<s>', bt[k][0], bt[k+1][0] if k+1<len(bt) else '</s>')
for ref in [r['transcription'] or '' for r in rows('Train_reliable') if r['recommended_validation']!='1']+[r['transcription'] or '' for r in rows('Train_religious') if r['book']!='JDG']:
    bt=bases(tokens(ref,False))
    for k in range(len(bt)): CTX[ctxkey(bt,k)][bt[k][1]]+=1
def minority(bt,k,tone):
    c=CTX.get(ctxkey(bt,k)); n=sum(c.values()) if c else 0
    if n<5: return None
    return c[tone]<max(c.values())
def align(r,h):
    n,m=len(r),len(h); M=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): M[i][0]=i
    for j in range(m+1): M[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1): M[i][j]=min(M[i-1][j]+1,M[i][j-1]+1,M[i-1][j-1]+(r[i-1]!=h[j-1]))
    i,j=n,m; ed=[]
    while i>0 or j>0:
        if i>0 and j>0 and M[i][j]==M[i-1][j-1]+(r[i-1]!=h[j-1]):
            if r[i-1]!=h[j-1]: ed.append(('ton' if _base_tone(r[i-1])[0]==_base_tone(h[j-1])[0] else 'lettres',i-1,r[i-1],h[j-1]))
            i-=1; j-=1
        elif i>0 and M[i][j]==M[i-1][j]+1: ed.append(('suppression',i-1,r[i-1],None)); i-=1
        else: ed.append(('insertion',i,None,h[j-1])); j-=1
    return ed[::-1]
# ---------- table des candidats ----------
CL=[]
for x in NBD['items']:
    REF=tokens(x['ref'],False)
    if not REF: continue
    ws=WS[x['id']]; H=x['hyps']; n=len(H)
    c=dict(id=x['id'],gen=x['group']=='general',w=math.sqrt(len(REF)),R=REF,texts=[h['text'] for h in H])
    c['toks']=[tokens(t,False) for t in c['texts']]
    c['err']=[_distance(REF,t)/len(REF) for t in c['toks']]
    for k,d,src in (('r32',-1,'rank32'),('r64',-1,'rank64'),('wh',-1,'wh_rank'),('whg',False,'wh_greedy'),('comb32',np.nan,'comb32'),('comb64',np.nan,'comb64'),('ctc',np.nan,'ctc'),('lm',np.nan,'lmU'),('nw',0,'nw'),('oovc',0,'oovc')):
        c[k]=[h.get(src,d) for h in H]
    tk=[];lpl=[]
    for t in c['texts']:
        ids,lp=ws[t]; tk.append(list(ids)); lpl.append(np.asarray(lp,dtype=np.float64))
    Wsum=np.array([l.sum() for l in lpl]); ntok=np.array([len(l) for l in lpl],float)
    nchar=np.array([len(t.replace(' ',''))+1 for t in c['texts']],float); nsyl=np.array([len(t)+1 for t in c['toks']],float)
    c['W_sum']=Wsum; c['W_tok']=Wsum/ntok*ntok.mean(); c['W_char']=Wsum/nchar*nchar.mean(); c['W_syl']=Wsum/nsyl*nsyl.mean()
    p0=c['r32'].index(0); c['p0']=p0; loc=[]
    for j in range(n):
        a,la,b,lb=tk[j],lpl[j],tk[p0],lpl[p0]; m=min(len(a),len(b)); p=0
        while p<m and a[p]==b[p]: p+=1
        q=0
        while q<m-p and a[len(a)-1-q]==b[len(b)-1-q]: q+=1
        loc.append(float(la[p:len(la)-q].sum()-lb[p:len(lb)-q].sum()))
    c['W_loc']=loc
    oth=[c['comb32'][j] for j in range(n) if c['r32'][j]>0]
    c['margin']=c['comb32'][p0]-max(oth) if oth else 1e9
    CL.append(c)
N=len(CL); K=max(len(c['texts']) for c in CL); AR=np.arange(N)
def pad(key,fill=np.nan,dt=float):
    M=np.full((N,K),fill,dtype=dt)
    for i,c in enumerate(CL): M[i,:len(c[key])]=c[key]
    return M
ERR=pad('err'); R32=pad('r32',-1,int); R64=pad('r64',-1,int); WHR=pad('wh',-1,int); WHG=pad('whg',False,bool); OOVC=pad('oovc',0,int)
F={k:pad(k) for k in ('comb32','comb64','ctc','lm','nw','W_sum','W_tok','W_char','W_syl','W_loc')}
P=R32>=0; E=R64>=0; WH8=WHR>=0; WHM=WH8|WHG; U=P|WHM
GEN=np.array([c['gen'] for c in CL]); Wt=np.array([c['w'] for c in CL]); P0=np.array([c['p0'] for c in CL]); MARG=np.array([c['margin'] for c in CL])
assert (WHR==0).any(1).all() and WHG.any(1).all()
WH0=(WHR==0).argmax(1); WHGI=WHG.argmax(1); ALL=np.ones(N,bool)
if A.tune_from:
    tids={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}
    TUNE=np.array([c['id'] in tids for c in CL]); EVAL=~TUNE; MODE='reglage_sur_echantillon_1000_test_sur_les_autres_clips'
else:
    rg=random.Random(A.seed); FOLD=np.zeros(N,int)
    for gm in (GEN,~GEN):
        ix=list(np.where(gm)[0]); rg.shuffle(ix)
        for r,i in enumerate(ix): FOLD[i]=r%A.folds
    EVAL=ALL.copy(); MODE='validation_croisee_%d_plis_par_clip'%A.folds
def comp(e,sel):
    o={}
    for g,gm in (('general',GEN),('religieux',~GEN)):
        m=sel&gm; o[g]=r5((Wt[m]*e[m]).sum()/Wt[m].sum()) if m.any() else None
    o['composite']=r5((o['general'] or 0)+0.5*(o['religieux'] or 0)); return o
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN
    return (EV[:,g]*Wt[g]).sum(1)/Wt[g].sum()+0.5*(EV[:,r]*Wt[r]).sum(1)/Wt[r].sum()
def pick(Sc,M): return np.where(M,Sc,-np.inf).argmax(1)
def errs(idx): return ERR[AR,idx]
def omin(M): return np.where(M,ERR,np.inf).min(1)
rng=np.random.default_rng(A.seed)
IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(A.boot,len(IG)))]; BR=IR[rng.integers(0,len(IR),(A.boot,len(IR)))]
def bcomp(e): return (Wt[BG]*e[BG]).sum(1)/Wt[BG].sum(1)+0.5*(Wt[BR]*e[BR]).sum(1)/Wt[BR].sum(1)
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0)
    return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
OUT=dict(mode=MODE,clips=N,clips_evalues=int(EVAL.sum()),hyp_moy=dict(P_faisceau32=r1(P.sum(1).mean()),E_faisceau64=r1(E.sum(1).mean()),whisper=r1(WHM.sum(1).mean()),union_P_whisper=r1(U.sum(1).mean())))
e_prod=errs(P0); e_wh=errs(WH0); e_whg=errs(WHGI)
OUT['controles']=dict(scores_whisper=WSD['stats'],top1_production_egal_argmax_comb32=int((pick(F['comb32'],P)==P0).sum()),
    top1_uniforme_0p5_egal_production_pct=r1(100*(pick(F['ctc']+0.5*F['lm']+0.5*F['nw'],P)==P0).mean()),
    hyp_w2v_avec_car_hors_vocab=int(((OOVC>0)&P).sum()),hyp_whisper_avec_car_hors_vocab=int(((OOVC>0)&WHM).sum()))
# ---------- etape 1 : complementarite ----------
sc={'w2v_kenlm_top1':e_prod,'whisper_top1_faisceau8':e_wh,'whisper_glouton':e_whg,'w2v_kenlm_top1_faisceau64':errs(pick(F['comb64'],E)),
    'oracle_w2v@8':omin(P&(R32<8)),'oracle_w2v@16':omin(P),'oracle_w2v@32_faisceau64':omin(E),'oracle_whisper@8':omin(WH8),'oracle_whisper@8+glouton':omin(WHM),
    'oracle_top1_combines':np.minimum(e_prod,e_wh),'oracle_nbest_combines_w2v16+whisper8':omin(U),'oracle_nbest_combines_w2v32+whisper8':omin(E|WHM)}
S1={'scores':{k:comp(v,ALL) for k,v in sc.items()}}
def pcts(sel):
    return dict(clips=int(sel.sum()),whisper_meilleur_pct=r1(100*(e_wh<e_prod)[sel].mean()),w2v_meilleur_pct=r1(100*(e_prod<e_wh)[sel].mean()),egalite_pct=r1(100*(e_prod==e_wh)[sel].mean()))
S1['comparaison_par_clip']={g:pcts(m) for g,m in (('tous',ALL),('general',GEN),('religieux',~GEN))}
same=P0==WH0
S1['accord_top1']=dict(textes_identiques_pct=r1(100*same.mean()),erreur_moy_si_accord=r5(e_prod[same].mean()),erreur_moy_w2v_si_desaccord=r5(e_prod[~same].mean()),erreur_moy_whisper_si_desaccord=r5(e_wh[~same].mean()))
cnt=collections.Counter(); mino=collections.Counter()
for i,c in enumerate(CL):
    ew=align(c['R'],c['toks'][P0[i]]); eh=align(c['R'],c['toks'][WH0[i]])
    kw={(z[0],z[1]):z for z in ew}; kh={(z[0],z[1]):z for z in eh}
    for k,z in kw.items():
        if k in kh: cnt[('communes',k[0])]+=1; cnt[('identiques',k[0])]+=int(kh[k][3]==z[3])
        else: cnt[('w2v_seul',k[0])]+=1
    for k in kh:
        if k not in kw: cnt[('whisper_seul',k[0])]+=1
    posw={z[1] for z in ew if z[0]!='insertion'}; posh={z[1] for z in eh if z[0]!='insertion'}
    tonw={z[1] for z in ew if z[0]=='ton'}; tonh={z[1] for z in eh if z[0]=='ton'}
    bt=bases(c['R'])
    for k in range(len(bt)):
        m=minority(bt,k,bt[k][1])
        if m is None: continue
        t='ton_ref_minoritaire' if m else 'ton_ref_majoritaire'
        mino[(t,'n')]+=1; mino[(t,'w2v_correct')]+=int(k not in posw); mino[(t,'whisper_correct')]+=int(k not in posh)
        if k in tonw: mino[(t,'w2v_erreur_ton')]+=1; mino[(t,'w2v_erreur_ton_whisper_correct')]+=int(k not in posh)
        if k in tonh: mino[(t,'whisper_erreur_ton')]+=1; mino[(t,'whisper_erreur_ton_w2v_correct')]+=int(k not in posw)
ty={}
for t in ('ton','lettres','insertion','suppression'):
    a,b,co,idn=cnt[('w2v_seul',t)],cnt[('whisper_seul',t)],cnt[('communes',t)],cnt[('identiques',t)]
    ty[t]=dict(w2v_total=a+co,whisper_total=b+co,communes=co,communes_identiques=idn,w2v_seul=a,whisper_seul=b,part_communes_pct=r1(100*co/max(1,a+b+co)))
S1['erreurs_top1_par_type']=ty
tm={}
for t in ('ton_ref_minoritaire','ton_ref_majoritaire'):
    n=mino[(t,'n')]; tm[t]=dict(syllabes=n,w2v_correct_pct=r1(100*mino[(t,'w2v_correct')]/max(1,n)),whisper_correct_pct=r1(100*mino[(t,'whisper_correct')]/max(1,n)),
        w2v_erreurs_ton=mino[(t,'w2v_erreur_ton')],dont_whisper_correct_pct=r1(100*mino[(t,'w2v_erreur_ton_whisper_correct')]/max(1,mino[(t,'w2v_erreur_ton')])),
        whisper_erreurs_ton=mino[(t,'whisper_erreur_ton')],dont_w2v_correct_pct=r1(100*mino[(t,'whisper_erreur_ton_w2v_correct')]/max(1,mino[(t,'whisper_erreur_ton')])))
S1['tons_minoritaires']=tm
OUT['etape1_complementarite']=S1
# ---------- paires top1 / alternative ----------
PAIRS=[]
for i,c in enumerate(CL):
    p=P0[i]; tp=c['toks'][p]; btp=bases(tp)
    for j in range(len(c['texts'])):
        if j==p or c['err'][j]==c['err'][p]: continue
        ed=align(tp,c['toks'][j]); n=len(ed); jb=c['err'][j]<c['err'][p]
        cat='1_ton' if n==1 and ed[0][0]=='ton' else '1_autre' if n==1 else '2' if n==2 else '3+'
        mn=-1
        if cat=='1_ton':
            v=minority(btp,ed[0][1],_base_tone(ed[0][3] if jb else ed[0][2])[1]); mn=-1 if v is None else int(v)
        PAIRS.append((i,j,cat,mn,jb))
PI=np.array([p[0] for p in PAIRS],int); PJ=np.array([p[1] for p in PAIRS],int); PC=np.array([p[2] for p in PAIRS]); PMN=np.array([p[3] for p in PAIRS]); PJB=np.array([p[4] for p in PAIRS],bool)
def pairacc(Sc,M):
    sel=M[PI,PJ]&EVAL[PI]; d=Sc[PI,PJ]-Sc[PI,P0[PI]]; ok=np.where(d==0,0.5,((d>0)==PJB).astype(float)); o={}
    for nm,m in (('toutes',sel),('1_ton',sel&(PC=='1_ton')),('1_ton_bonne_minoritaire',sel&(PC=='1_ton')&(PMN==1)),('1_ton_bonne_majoritaire',sel&(PC=='1_ton')&(PMN==0)),('1_autre',sel&(PC=='1_autre')),('2',sel&(PC=='2')),('3+',sel&(PC=='3+'))):
        o[nm]=dict(n=int(m.sum()),bon_choix_pct=r1(100*ok[m].mean()) if m.any() else None,alternative_meilleure_pct=r1(100*PJB[m].mean()) if m.any() else None)
    return o
def rankavg(v):
    o=np.argsort(v,kind='mergesort'); vs=v[o]; r=np.empty(len(v)); i=0
    while i<len(v):
        j=i
        while j+1<len(v) and vs[j+1]==vs[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0; i=j+1
    return r
def disc(Sc,M):
    pc=0.0; pt=0; cs=[]; cl=[]; sp=[]
    for i in np.where(EVAL)[0]:
        js=np.where(M[i])[0]
        if len(js)<2: continue
        e=ERR[i,js]; s=Sc[i,js]
        if np.all(e==e[0]): continue
        de=e[:,None]-e[None,:]; ds=s[:,None]-s[None,:]; m=de<0
        pt+=int(m.sum()); pc+=float((ds[m]>0).sum()+0.5*(ds[m]==0).sum())
        cs.append(s-s.max()); cl.append(e==e.min())
        if len(js)>=3:
            ra=rankavg(s); rb=rankavg(-e)
            if ra.std()>0 and rb.std()>0: sp.append(np.corrcoef(ra,rb)[0,1])
    s=np.concatenate(cs); l=np.concatenate(cl).astype(float); n1=l.sum(); n0=len(l)-n1
    rk=rankavg(s); auc=(rk[l==1].sum()+n1-n1*(n1+1)/2)/(n1*n0)
    o=np.argsort(-s,kind='mergesort'); lo=l[o]; prec=np.cumsum(lo)/np.arange(1,len(lo)+1); apr=(prec*lo).sum()/n1
    return dict(auc_paires_intra_clip=r5(pc/pt),paires=pt,roc_auc_meilleure_hyp=r5(auc),pr_auc_meilleure_hyp=r5(apr),taux_positifs=r5(n1/len(l)),spearman_score_moins_erreur=r5(np.mean(sp)) if sp else None,clips=len(cs))
# ---------- etape 4 : reclassement ----------
LAM=[0.02,0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0]; WV=['sum','tok','char','syl','loc']; TAU=[0.25,0.5,1.0,2.0,3.0,5.0]
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]
def build(c):
    if c['k']=='wh': return F['W_'+c['wv']]
    Sc=F['ctc']+c['a']*F['lm']+c['b']*F['nw'] if c['k']=='uni' else F[c['comb']]
    return Sc+c['l']*F['W_'+c['wv']] if c.get('l') else Sc
def choose(c,M):
    if c['k']=='sel': return np.where(MARG<c['tau'],pick(build(c['base']),M),P0)
    return pick(build(c),M)
def families(M,cb):
    ctrl=([{'k':'beam','comb':cb}] if cb else [])+[{'k':'uni','a':a,'b':b} for a,b in AB]
    fus=ctrl+[{'k':'uni','a':a,'b':b,'l':l,'wv':w} for a,b in AB for l in LAM for w in WV]+([{'k':'beam','comb':cb,'l':l,'wv':w} for l in LAM for w in WV] if cb else [])
    base=(lambda l,w:{'k':'beam','comb':cb,'l':l,'wv':w}) if cb else (lambda l,w:{'k':'uni','a':0.5,'b':0.5,'l':l,'wv':w})
    sel=[{'k':'sel','tau':t,'base':base(l,w)} for t in TAU for l in LAM for w in WV]
    who=[{'k':'wh','wv':w} for w in WV[:4]]
    return {'controle_ctc_kenlm_reregle':ctrl,'fusion_ctc_kenlm_whisper':fus,'reclassement_selectif':sel,'whisper_seul':who}
def fit(cfgs,M):
    IX=np.stack([choose(c,M) for c in cfgs]); EV=ERR[AR[None,:],IX]
    if A.tune_from:
        b=int(np.argmin(compv(EV,TUNE))); return EV[b],IX[b],[cfgs[b]]
    oe=np.zeros(N); oi=np.zeros(N,int); ch=[]
    for f in range(A.folds):
        b=int(np.argmin(compv(EV,FOLD!=f))); m=FOLD==f; oe[m]=EV[b,m]; oi[m]=IX[b,m]; ch.append(cfgs[b])
    return oe,oi,ch
def oofscore(ch):
    if A.tune_from: return build(ch[0])
    Sc=np.full((N,K),np.nan)
    for f,c in enumerate(ch): m=FOLD==f; Sc[m]=build(c)[m]
    return Sc
def errdelta(oi):
    fx=collections.Counter(); br=collections.Counter(); nch=0
    for i in np.where(EVAL&(oi!=P0))[0]:
        c=CL[i]; nch+=1
        a=collections.Counter((z[0],z[1]) for z in align(c['R'],c['toks'][P0[i]])); b=collections.Counter((z[0],z[1]) for z in align(c['R'],c['toks'][oi[i]]))
        fx.update(k[0] for k in (a-b).elements()); br.update(k[0] for k in (b-a).elements())
    return dict(clips_modifies=nch,erreurs_corrigees=dict(fx),erreurs_creees=dict(br),solde_corrigees_moins_creees=sum(fx.values())-sum(br.values()))
SETS={'P_production_faisceau32_16hyp':(P,'comb32'),'E_faisceau64_32hyp':(E,'comb64'),'U_w2v16_plus_whisper8':(U,None)}
S4={}; OOFP={}; TAB=[]
r0=comp(e_prod,EVAL)['composite']
for X,(M,cb) in SETS.items():
    om=omin(M); oc=comp(om,EVAL)['composite']
    res={'_reference':dict(production_top1=comp(e_prod,EVAL),oracle_ensemble=comp(om,EVAL),ecart_oracle=r5(r0-oc))}
    fitted={nm:fit(cf,M) for nm,cf in families(M,cb).items()}
    ectrl=fitted['controle_ctc_kenlm_reregle'][0]
    for nm,(oe,oi,ch) in fitted.items():
        rc=comp(oe,EVAL); bp=boot(oe,e_prod); bc=boot(oe,ectrl) if nm!='controle_ctc_kenlm_reregle' else None
        res[nm]=dict(score=rc,delta_vs_production=r5(rc['composite']-r0),bootstrap_vs_production=bp,bootstrap_vs_controle=bc,
            clips_ameliores_pct=r1(100*(oe<e_prod-1e-12)[EVAL].mean()),clips_degrades_pct=r1(100*(oe>e_prod+1e-12)[EVAL].mean()),
            choix_different_du_top1_pct=r1(100*(oi!=P0)[EVAL].mean()),choix_hyp_whisper_hors_w2v_pct=r1(100*(~P[AR,oi])[EVAL].mean()),
            part_ecart_oracle_recuperee_pct=r1(100*(r0-rc['composite'])/(r0-oc)) if r0>oc else None,configs_choisies=ch)
        if nm in ('fusion_ctc_kenlm_whisper','reclassement_selectif','whisper_seul'): res[nm]['bilan_erreurs']=errdelta(oi)
        if X.startswith('P') and nm in ('fusion_ctc_kenlm_whisper','controle_ctc_kenlm_reregle'): OOFP[nm]=oofscore(ch)
        TAB.append([X,nm,rc['general'],rc['religieux'],rc['composite'],r5(rc['composite']-r0),bp['ic95'][0],bp['ic95'][1],bc['delta_moy'] if bc else '',bc['ic95'][0] if bc else '',bc['ic95'][1] if bc else '',res[nm]['part_ecart_oracle_recuperee_pct']])
    S4[X]=res
# ---------- etape 3 : pouvoir discriminant sur le N-best de production ----------
SC={'ctc_exact':F['ctc'],'kenlm':F['lm'],'kenlm_plus_bonus_mots':0.5*F['lm']+0.5*F['nw'],'fusion_ctc_kenlm_uniforme_0p5':F['ctc']+0.5*F['lm']+0.5*F['nw'],
    'fusion_faisceau_production':F['comb32'],'whisper_somme':F['W_sum'],'whisper_par_jeton':F['W_tok'],'whisper_par_caractere':F['W_char'],'whisper_par_syllabe':F['W_syl'],
    'whisper_difference_locale':F['W_loc'],'controle_reregle_hors_pli':OOFP['controle_ctc_kenlm_reregle'],'fusion_plus_whisper_hors_pli':OOFP['fusion_ctc_kenlm_whisper']}
OUT['etape3_pouvoir_discriminant']={k:dict(discrimination=disc(v,P),paires_top1_alternative=pairacc(v,P)) for k,v in SC.items()}
OUT['etape3_pouvoir_discriminant_union']={k:dict(discrimination=disc(SC[k],U),paires_top1_alternative=pairacc(SC[k],U)) for k in ('fusion_ctc_kenlm_uniforme_0p5','whisper_somme','whisper_par_jeton')}
OUT['etape4_reclassement']=S4
OUT['duree_s']=round(time.time()-t00)
json.dump(OUT,open(A.out,'w'),ensure_ascii=False,indent=1)
with open(A.out.replace('.json','.csv'),'w') as f:
    f.write('ensemble;methode;general;religieux;composite;delta_vs_production;ic95_bas;ic95_haut;delta_vs_controle;ic95c_bas;ic95c_haut;part_ecart_oracle_pct'+chr(10))
    for r in TAB: f.write(';'.join(str(v) for v in r)+chr(10))
print('ETAPE1',json.dumps(S1['scores'],ensure_ascii=False))
print('PAR_CLIP',json.dumps(S1['comparaison_par_clip'],ensure_ascii=False))
print('TYPES',json.dumps(S1['erreurs_top1_par_type'],ensure_ascii=False))
print('TONS_MIN',json.dumps(S1['tons_minoritaires'],ensure_ascii=False))
for k,v in OUT['etape3_pouvoir_discriminant'].items(): print('DISC',k,json.dumps(v['discrimination']),'paires_1ton',json.dumps(v['paires_top1_alternative']['1_ton']),'toutes',json.dumps(v['paires_top1_alternative']['toutes']))
for r in TAB: print('TAB',r)
print('CONTROLES',json.dumps(OUT['controles']))
print('FIN_ANALYSE',MODE,'clips',N,'duree',OUT['duree_s'])
