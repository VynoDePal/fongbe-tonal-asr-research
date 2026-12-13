# Analyse du smoke test Mini-AED (CPU, aucun entrainement) : choix du checkpoint par validation croisee sur les
# 1 000 clips de reglage uniquement, puis reclassement du N-best W2V-BERT + KenLM evalue sur les 2 590 clips
# independants. A (textuel) et B (AED) sur exactement les memes hypotheses ; B avec memoire originale et permutee.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, json, pickle, math, random, csv, argparse, collections, time
import numpy as np
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens, _distance, _base_tone
ap=argparse.ArgumentParser()
ap.add_argument('--nb',required=True); ap.add_argument('--sc',required=True); ap.add_argument('--i8',default='')
ap.add_argument('--tune-from',default=''); ap.add_argument('--smoke',action='store_true')
ap.add_argument('--runs',default=S+'/runs/aed_A,'+S+'/runs/aed_B'); ap.add_argument('--out',required=True)
ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--folds',type=int,default=5)
A=ap.parse_args(); t00=time.time()
def r5(v): return None if v is None else round(float(v),5)
def r1(v): return None if v is None else round(float(v),1)
NBI={x['id']:x for x in pickle.load(open(A.nb,'rb'))['items']}
SC=pickle.load(open(A.sc,'rb')); KEYS=SC['keys']
KA=sorted([k for k in KEYS if k[0]=='A'],key=lambda k:int(k[1:])); KB=sorted([k for k in KEYS if k[0]=='B' and k[1].isdigit()],key=lambda k:int(k[1:]))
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
I8=pickle.load(open(A.i8,'rb'))['clips'] if A.i8 else {}
CL=[]
for cid in SC['order']:
    x=NBI[cid]; REF=tokens(x['ref'],False)
    if not REF: continue
    rec=SC['clips'][cid]; H=[h for h in x['hyps'] if h.get('rank32',-1)>=0 or h.get('rank64',-1)>=0]
    assert [h['text'] for h in H]==rec['texts'], cid
    texts=rec['texts']; toks=[tokens(t,False) for t in texts]
    c=dict(id=cid,gen=x['group']=='general',w=math.sqrt(len(REF)),R=REF,texts=texts,toks=toks,err=[_distance(REF,t)/len(REF) for t in toks])
    for k,d,src in (('r32',-1,'rank32'),('r64',-1,'rank64'),('comb32',np.nan,'comb32'),('comb64',np.nan,'comb64'),('ctc',np.nan,'ctc'),('lm',np.nan,'lmU'),('nw',0,'nw')):
        c[k]=[h.get(src,d) for h in H]
    c['NT']=list(np.asarray(rec['ntok'][:-1],float)); c['refnt']=float(rec['ntok'][-1])
    for k in KEYS: c[k]=list(rec['scores'][k][:-1]); c['ref_'+k]=float(rec['scores'][k][-1])
    for k,v in I8.get(cid,{}).items(): c['i8_'+k]=list(v[:-1])
    p0=c['r32'].index(0); c['p0']=p0
    oth=[c['comb32'][j] for j in range(len(H)) if c['r32'][j]>0]; c['margin']=c['comb32'][p0]-max(oth) if oth else 1e9
    CL.append(c)
N=len(CL); K=max(len(c['texts']) for c in CL); AR=np.arange(N)
def pad(key,fill=np.nan,dt=float):
    M=np.full((N,K),fill,dtype=dt)
    for i,c in enumerate(CL): M[i,:len(c[key])]=c[key]
    return M
ERR=pad('err'); R32=pad('r32',-1,int); R64=pad('r64',-1,int)
F={k:pad(k) for k in ('comb32','comb64','ctc','lm','nw','NT')}
NTM=np.nanmean(F['NT'],1)[:,None]
def addfeat(name,M): F[name]=M; F[name+'/tok']=M/F['NT']*NTM
for k in KEYS: addfeat(k,pad(k))
I8K=sorted(set(k for c in CL for k in c if k.startswith('i8_')))
for k in I8K: addfeat(k[3:],pad(k))
P=R32>=0; E=R64>=0; ALL=np.ones(N,bool)
GEN=np.array([c['gen'] for c in CL]); Wt=np.array([c['w'] for c in CL]); P0=np.array([c['p0'] for c in CL]); MARG=np.array([c['margin'] for c in CL])
if A.smoke:
    rg=random.Random(0); ids=[c['id'] for c in CL]; TID=set(rg.sample(ids,len(ids)//2)); MODE='essai_moitie_moitie'
else:
    TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}; MODE='reglage_1000_clips_test_2590_clips_independants'
TUNE=np.array([c['id'] in TID for c in CL]); EVAL=~TUNE
rg=random.Random(A.seed); FOLD=np.full(N,-1)
for gm in (GEN,~GEN):
    ix=list(np.where(gm&TUNE)[0]); rg.shuffle(ix)
    for r,i in enumerate(ix): FOLD[i]=r%A.folds
def comp(e,sel):
    o={}
    for g,gm in (('general',GEN),('religieux',~GEN)):
        m=sel&gm; o[g]=r5((Wt[m]*e[m]).sum()/Wt[m].sum()) if m.any() else None
    o['composite']=r5((o['general'] or 0)+0.5*(o['religieux'] or 0)); return o
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN; out=np.zeros(EV.shape[0])
    if g.any(): out+=(EV[:,g]*Wt[g]).sum(1)/Wt[g].sum()
    if r.any(): out+=0.5*(EV[:,r]*Wt[r]).sum(1)/Wt[r].sum()
    return out
def pick(Sc,M): return np.where(M,Sc,-np.inf).argmax(1)
def omin(M): return np.where(M,ERR,np.inf).min(1)
brng=np.random.default_rng(A.seed)
IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[brng.integers(0,len(IG),(A.boot,len(IG)))] if len(IG) else None
BR=IR[brng.integers(0,len(IR),(A.boot,len(IR)))] if len(IR) else None
def bcomp(e):
    o=np.zeros(A.boot)
    if BG is not None: o+=(Wt[BG]*e[BG]).sum(1)/Wt[BG].sum(1)
    if BR is not None: o+=0.5*(Wt[BR]*e[BR]).sum(1)/Wt[BR].sum(1)
    return o
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0)
    return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
def rankavg(v):
    o=np.argsort(v,kind='mergesort'); vs=v[o]; r=np.empty(len(v)); i=0
    while i<len(v):
        j=i
        while j+1<len(v) and vs[j+1]==vs[i]: j+=1
        r[o[i:j+1]]=(i+j)/2.0; i=j+1
    return r
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]
LAM=[0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0]; TAU=[0.5,1.0,2.0,3.0,5.0]; WV=['','/tok']
def build(c):
    Sc=F[c['beam']].copy() if 'beam' in c else F['ctc']+c['a']*F['lm']+c['b']*F['nw']
    for f,l in c['feat']: Sc=Sc+l*F[f]
    return Sc
def choose(c,M):
    ix=pick(build(c),M)
    return np.where(MARG<c['tau'],ix,P0) if 'tau' in c else ix
def fam_ctrl(cb): return [{'a':a,'b':b,'feat':[]} for a,b in AB]+([{'beam':cb,'feat':[]}] if cb else [])
def fam_dec(k,cb): return [{'a':a,'b':b,'feat':[(k+w,l)]} for a,b in AB for l in LAM for w in WV]+([{'beam':cb,'feat':[(k+w,l)]} for l in LAM for w in WV] if cb else [])
def fam_both(ka,kb): return [{'a':a,'b':b,'feat':[(ka,la),(kb,lb)]} for a in (0.25,0.5,0.75) for b in (0.0,0.5,1.0) for la in LAM for lb in LAM]
def fam_sel(k,cb): return [{'beam':cb,'feat':[(k+w,l)],'tau':t} for l in LAM for w in WV for t in TAU]
def evalcfgs(cfgs,M):
    IX=np.stack([choose(c,M) for c in cfgs]); return IX,ERR[AR[None,:],IX]
def fit(cfgs,M):
    IX,EV=evalcfgs(cfgs,M); b=int(np.argmin(compv(EV,TUNE))); return EV[b],IX[b],cfgs[b]
def cv(cfgs,M):
    IX,EV=evalcfgs(cfgs,M); oe=np.zeros(N)
    for f in range(A.folds):
        tr=TUNE&(FOLD!=f); te=TUNE&(FOLD==f)
        if not te.any() or not tr.any(): continue
        b=int(np.argmin(compv(EV,tr))); oe[te]=EV[b,te]
    return comp(oe,TUNE)['composite']
def swap(c,old,new):
    d=dict(c); d['feat']=[((new+f[len(old):]) if f.split('/')[0]==old else f,l) for f,l in c['feat']]; return d
def errdelta(oi):
    fx=collections.Counter(); br=collections.Counter(); nch=0
    for i in np.where(EVAL&(oi!=P0))[0]:
        c=CL[i]; nch+=1
        a=collections.Counter((z[0],z[1]) for z in align(c['R'],c['toks'][P0[i]])); b=collections.Counter((z[0],z[1]) for z in align(c['R'],c['toks'][oi[i]]))
        fx.update(k[0] for k in (a-b).elements()); br.update(k[0] for k in (b-a).elements())
    return dict(clips_modifies=nch,erreurs_corrigees=dict(fx),erreurs_creees=dict(br),solde_corrigees_moins_creees=sum(fx.values())-sum(br.values()))
# ---------- choix du checkpoint : validation croisee sur les clips de reglage seulement ----------
e_prod=ERR[AR,P0]
SEL=dict(production_reglage=comp(e_prod,TUNE)['composite'],controle_cv_reglage=cv(fam_ctrl('comb32'),P),A={k:cv(fam_dec(k,'comb32'),P) for k in KA},B={k:cv(fam_dec(k,'comb32'),P) for k in KB})
kA=min(KA,key=lambda k:SEL['A'][k]); kB=min(KB,key=lambda k:SEL['B'][k]); kBp='Bp'+kB[1:]
SEL['retenus']=dict(A=kA,B=kB)
# ---------- reclassement sur les clips independants ----------
r0=comp(e_prod,EVAL)['composite']; RES={}; TAB=[]; KEEP={}
CTRL='controle_ctc_kenlm_reregle'
for X,(M,cb) in {'P_production_16hyp':(P,'comb32'),'E_faisceau64_32hyp':(E,'comb64')}.items():
    oc=comp(omin(M),EVAL)['composite']; R={'_reference':dict(production=comp(e_prod,EVAL),oracle=comp(omin(M),EVAL),ecart_oracle=r5(r0-oc))}
    meth={CTRL:fit(fam_ctrl(cb),M)}
    meth['plus_A_textuel']=fit(fam_dec(kA,cb),M)
    meth['plus_B_aed']=fit(fam_dec(kB,cb),M)
    cBp=swap(meth['plus_B_aed'][2],kB,kBp); iBp=choose(cBp,M); meth['plus_B_memoire_permutee_config_B']=(ERR[AR,iBp],iBp,cBp)
    meth['plus_B_memoire_permutee_rereglee']=fit(fam_dec(kBp,cb),M)
    meth['plus_A_et_B']=fit(fam_both(kA,kB),M)
    meth['plus_B_selectif']=fit(fam_sel(kB,cb),M)
    ec=meth[CTRL][0]; eA=meth['plus_A_textuel'][0]
    for nm,(oe,oi,cf) in meth.items():
        rc=comp(oe,EVAL); bp=boot(oe,e_prod); bc=boot(oe,ec) if nm!=CTRL else None; ba=boot(oe,eA) if nm.startswith('plus_B') else None
        R[nm]=dict(score=rc,delta_vs_production=r5(rc['composite']-r0),bootstrap_vs_production=bp,bootstrap_vs_controle=bc,bootstrap_vs_A=ba,config=cf,
            choix_different_pct=r1(100*(oi!=P0)[EVAL].mean()),clips_ameliores_pct=r1(100*(oe<e_prod-1e-12)[EVAL].mean()),clips_degrades_pct=r1(100*(oe>e_prod+1e-12)[EVAL].mean()),
            part_ecart_oracle_pct=r1(100*(r0-rc['composite'])/(r0-oc)) if r0>oc else None,bilan_erreurs=errdelta(oi))
        TAB.append([X,nm,rc['general'],rc['religieux'],rc['composite'],r5(rc['composite']-r0),bp['ic95'][0],bp['ic95'][1],bc['delta_moy'] if bc else '',bc['ic95'][0] if bc else '',bc['ic95'][1] if bc else '',ba['delta_moy'] if ba else '',ba['ic95'][0] if ba else '',ba['ic95'][1] if ba else '',R[nm]['part_ecart_oracle_pct']])
    RES[X]=R; KEEP[X]=meth
KP=KEEP['P_production_16hyp']
# ---------- paires top 1 / alternative (production, clips independants) ----------
PL=collections.defaultdict(list)
for i in np.where(EVAL)[0]:
    c=CL[i]; p=c['p0']; tp=c['toks'][p]; btp=bases(tp)
    for j in range(len(c['texts'])):
        if j==p or c['r32'][j]<0 or c['err'][j]==c['err'][p]: continue
        ed=align(tp,c['toks'][j]); n=len(ed); jb=c['err'][j]<c['err'][p]
        cat='1_ton' if n==1 and ed[0][0]=='ton' else '1_autre' if n==1 else '2' if n==2 else '3+'
        mn=-1
        if cat=='1_ton':
            v=minority(btp,ed[0][1],_base_tone(ed[0][3] if jb else ed[0][2])[1]); mn=-1 if v is None else int(v)
        PL['i'].append(i); PL['j'].append(j); PL['c'].append(cat); PL['m'].append(mn); PL['b'].append(jb)
PI=np.array(PL['i'],int); PJ=np.array(PL['j'],int); PC=np.array(PL['c']); PMN=np.array(PL['m'],int); PJB=np.array(PL['b'],bool)
CATS={'toutes':np.ones(len(PI),bool),'1_ton':PC=='1_ton','1_ton_bonne_minoritaire':(PC=='1_ton')&(PMN==1),'1_ton_bonne_majoritaire':(PC=='1_ton')&(PMN==0),'1_autre':PC=='1_autre','2':PC=='2','3+':PC=='3+'}
def pairacc(Sc):
    d=Sc[PI,PJ]-Sc[PI,P0[PI]]; ok=np.where(d==0,0.5,((d>0)==PJB).astype(float))
    return {nm:dict(n=int(m.sum()),bon_choix_pct=r1(100*ok[m].mean()) if m.any() else None) for nm,m in CATS.items()}
PS={'ctc_exact':F['ctc'],'kenlm':F['lm'],'fusion_faisceau_production':F['comb32'],'A_textuel_seul':F[kA],'B_aed_seul':F[kB],'B_memoire_permutee_seul':F[kBp],
    'controle_reregle':build(KP[CTRL][2]),'fusion_plus_A':build(KP['plus_A_textuel'][2]),'fusion_plus_B':build(KP['plus_B_aed'][2]),'fusion_plus_B_memoire_permutee':build(KP['plus_B_memoire_permutee_config_B'][2])}
PAIRS={k:pairacc(v) for k,v in PS.items()}
# ---------- tons minoritaires dans les transcriptions choisies ----------
def tonestats(oi):
    cnt=collections.Counter()
    for i in np.where(EVAL)[0]:
        c=CL[i]; ed=align(c['R'],c['toks'][oi[i]]); bad={z[1] for z in ed if z[0]!='insertion'}; bt=bases(c['R'])
        for k in range(len(bt)):
            m=minority(bt,k,bt[k][1])
            if m is None: continue
            t='min' if m else 'maj'; cnt[t]+=1; cnt[t+'_ok']+=int(k not in bad)
    return dict(syllabes_ton_minoritaire=cnt['min'],ton_minoritaire_correct_pct=r1(100*cnt['min_ok']/max(1,cnt['min'])),syllabes_ton_majoritaire=cnt['maj'],ton_majoritaire_correct_pct=r1(100*cnt['maj_ok']/max(1,cnt['maj'])))
TONES={nm:tonestats(oi) for nm,oi in (('production',P0),('controle_reregle',KP[CTRL][1]),('plus_A_textuel',KP['plus_A_textuel'][1]),('plus_B_aed',KP['plus_B_aed'][1]),('plus_B_memoire_permutee_config_B',KP['plus_B_memoire_permutee_config_B'][1]))}
# ---------- vraisemblance de la reference (clips independants) ----------
REFNLL={}
for k in (kA,kB,kBp):
    s=np.array([c['ref_'+k] for c in CL]); nt=np.array([c['refnt'] for c in CL]); o={}
    for g,gm in (('tous',ALL),('general',GEN),('religieux',~GEN)):
        m=EVAL&gm; o['nll_par_jeton_'+g]=r5(-s[m].sum()/nt[m].sum()) if m.any() else None
    top=F[k][AR,P0]; wr=EVAL&(e_prod>0)
    o['reference_preferee_au_top1_faux_pct']=r1(100*(s[wr]>top[wr]).mean()) if wr.any() else None
    REFNLL[k]=o
# ---------- INT8 (CPU, un thread) ----------
I8R={}
for k,mn in ((kA,'plus_A_textuel'),(kB,'plus_B_aed')):
    kc=k[0]+'c'+k[1:]; kq=k[0]+'q'+k[1:]
    if kc not in F or kq not in F: continue
    cpu=F[kc]; q=F[kq]; dq=np.abs(cpu-q)[P]; tot=0; ag=0; sp=[]
    for i in np.where(EVAL)[0]:
        js=np.where(P[i])[0]
        if len(js)<2: continue
        a=cpu[i,js]; b=q[i,js]; da=a[:,None]-a[None,:]; db=b[:,None]-b[None,:]; mk=np.triu(np.ones_like(da,bool),1)&(da!=0)
        tot+=int(mk.sum()); ag+=int(((da>0)==(db>0))[mk].sum())
        if len(js)>=3:
            ra=rankavg(a); rb=rankavg(b)
            if ra.std()>0 and rb.std()>0: sp.append(np.corrcoef(ra,rb)[0,1])
    cf,oi_f=KP[mn][2],KP[mn][1]; ic=choose(swap(cf,k,kc),P); iq=choose(swap(cf,k,kq),P)
    I8R[k]=dict(ecart_max_gpu_vs_cpu_fp32_nats=r5(np.nanmax(np.abs(F[k]-cpu)[P])),ecart_moyen_fp32_int8_nats=r5(dq.mean()),ecart_max_fp32_int8_nats=r5(dq.max()),
        spearman_intra_clip_moyen=r5(np.mean(sp)) if sp else None,accord_ordre_des_paires_pct=r1(100*ag/max(1,tot)),paires=tot,
        score_reclassement_fp32_gpu=comp(ERR[AR,oi_f],EVAL),score_reclassement_fp32_cpu=comp(ERR[AR,ic],EVAL),score_reclassement_int8=comp(ERR[AR,iq],EVAL),
        meme_choix_int8_et_fp32_cpu_pct=r1(100*(iq==ic)[EVAL].mean()),bootstrap_int8_vs_fp32_cpu=boot(ERR[AR,iq],ERR[AR,ic]),bootstrap_int8_vs_production=boot(ERR[AR,iq],e_prod))
# ---------- courbes d'apprentissage ----------
CURVES={}
for rd in A.runs.split(','):
    f=os.path.join(rd,'metrics.jsonl')
    if not os.path.exists(f): continue
    ev=[];tr=[]
    for l in open(f):
        d=json.loads(l); (ev if d['type']=='eval' else tr).append(d)
    o=dict(eval=ev,train=[{k:d.get(k) for k in ('step','loss','acc','gn','gn_cross','s_par_pas','saut')} for d in tr if d['step']%250==0 or d['step'] in (10,50,100)])
    es={d['step']:d for d in ev}; st=sorted(es)
    if len(st)>=2:
        s1=st[-1]; s0=[s for s in st if s<=s1-500]
        if s0:
            s0=s0[-1]; dr=100*(es[s0]['nll']-es[s1]['nll'])/es[s0]['nll']
            o['baisse_relative_nll_reglage_derniers_500_pas_pct']=r1(dr); o['encore_en_apprentissage']=bool(dr>1.0)
    CURVES[os.path.basename(rd.rstrip('/'))]=o
OUT=dict(mode=MODE,clips=N,clips_reglage=int(TUNE.sum()),clips_independants=int(EVAL.sum()),choix_checkpoint=SEL,reclassement=RES,paires_top1_alternative=PAIRS,
    tons_dans_transcriptions_choisies=TONES,vraisemblance_reference=REFNLL,int8=I8R,courbes=CURVES,duree_s=round(time.time()-t00))
json.dump(OUT,open(A.out,'w'),ensure_ascii=False,indent=1,default=lambda o:o.item() if hasattr(o,'item') else str(o))
with open(A.out.replace('.json','.csv'),'w') as f:
    f.write('ensemble;methode;general;religieux;composite;delta_vs_production;ic95_bas;ic95_haut;delta_vs_controle;ic95c_bas;ic95c_haut;delta_vs_A;ic95a_bas;ic95a_haut;part_ecart_oracle_pct'+chr(10))
    for r in TAB: f.write(';'.join(str(v) for v in r)+chr(10))
for nm,o in CURVES.items(): print('COURBE',nm,json.dumps([{k:d.get(k) for k in ('step','nll','acc','acc_ton','nll_memoire_permutee','acc_ton_memoire_permutee')} for d in o['eval']]),'baisse_500',o.get('baisse_relative_nll_reglage_derniers_500_pas_pct'),'en_apprentissage',o.get('encore_en_apprentissage'))
print('CHOIX',json.dumps(SEL))
for r in TAB: print('TAB',r)
for k,v in PAIRS.items(): print('PAIRES',k,json.dumps({z:v[z]['bon_choix_pct'] for z in v}),json.dumps({z:v[z]['n'] for z in v}))
print('TONS',json.dumps(TONES))
print('REF',json.dumps(REFNLL))
print('INT8',json.dumps(I8R,default=str))
for X in RES:
    for nm in ('plus_A_textuel','plus_B_aed','plus_B_memoire_permutee_config_B'): print('BILAN',X,nm,json.dumps(RES[X][nm]['bilan_erreurs']),'config',json.dumps(RES[X][nm]['config']))
print('FIN_ANALYSE_AED',MODE,'clips',N,'duree',OUT['duree_s'])
