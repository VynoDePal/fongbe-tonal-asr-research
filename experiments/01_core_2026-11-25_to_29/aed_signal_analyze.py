# Origine du signal Whisper sur le N-best W2V-BERT + KenLM (analyse CPU, aucun entrainement).
# 1) Decomposition de la difference de log-probabilite alternative - top1 en prefixe / zone modifiee / suffixe / EOS.
# 2) Controles longueur et tokenisation. 3) Conditions audio / audio permute / silence ; acoustique = audio - silence.
# 4) Reclassement a ensemble de candidats identique (production, faisceau 64) et elargi (W2V 16 + Whisper 8).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, json, pickle, math, random, csv, argparse, collections, time
import numpy as np
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens, _distance, _base_tone
ap=argparse.ArgumentParser()
ap.add_argument('--nb',required=True); ap.add_argument('--wa',required=True); ap.add_argument('--ws',required=True); ap.add_argument('--wp',required=True)
ap.add_argument('--tune-from',default=''); ap.add_argument('--out',required=True)
ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261129)
A=ap.parse_args(); t00=time.time()
def r5(v): return None if v is None else round(float(v),5)
def r1(v): return None if v is None else round(float(v),1)
NB=pickle.load(open(A.nb,'rb'))['items']
W={k:pickle.load(open(f,'rb'))['scores'] for k,f in (('a',A.wa),('s',A.ws),('p',A.wp))}
if A.tune_from: TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}; MODE='reglage_1000_test_independant'
else: rg=random.Random(0); ids=[x['id'] for x in NB]; TID=set(rg.sample(ids,len(ids)//2)); MODE='essai_moitie_moitie'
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
def decomp(ia,la,ib,lb):
    a=list(ia[:-1]); b=list(ib[:-1]); na,nb=len(a),len(b); m=min(na,nb); p=0
    while p<m and a[p]==b[p]: p+=1
    q=0
    while q<m-p and a[na-1-q]==b[nb-1-q]: q+=1
    return dict(pref=la[:p].sum()-lb[:p].sum(),mod=la[p:na-q].sum()-lb[p:nb-q].sum(),suf=la[na-q:na].sum()-lb[nb-q:nb].sum(),eos=la[na]-lb[nb],nma=na-p-q,nmb=nb-p-q,q=q)
CL=[]
for x in NB:
    REF=tokens(x['ref'],False)
    if not REF: continue
    H=x['hyps']; texts=[h['text'] for h in H]; toks=[tokens(t,False) for t in texts]
    c=dict(id=x['id'],gen=x['group']=='general',w=math.sqrt(len(REF)),texts=texts,toks=toks,err=[_distance(REF,t)/len(REF) for t in toks])
    for k,d,src in (('r32',-1,'rank32'),('r64',-1,'rank64'),('wh',-1,'wh_rank'),('whg',False,'wh_greedy'),('comb32',np.nan,'comb32'),('comb64',np.nan,'comb64'),('ctc',np.nan,'ctc'),('lm',np.nan,'lmU'),('nw',0,'nw')):
        c[k]=[h.get(src,d) for h in H]
    for cd in 'asp':
        sc=W[cd][x['id']]; c['ids_'+cd]=[list(sc[t][0]) for t in texts]; c['lp_'+cd]=[np.asarray(sc[t][1],np.float64) for t in texts]
        c['W'+cd]=[l.sum() for l in c['lp_'+cd]]
    assert c['ids_a']==c['ids_s']==c['ids_p']
    p0=c['r32'].index(0); c['p0']=p0
    oth=[c['comb32'][j] for j in range(len(H)) if c['r32'][j]>0]; c['margin']=c['comb32'][p0]-max(oth) if oth else 1e9
    c['np']=sum(1 for r in c['r32'] if r>=0)
    CL.append(c)
# ---------- paires top1 / alternative du faisceau de production ----------
COMP=('pref','mod','suf','eos'); PR=collections.defaultdict(list)
for c in CL:
    p=c['p0']; tp=c['toks'][p]; btp=bases(tp)
    for j in range(len(c['texts'])):
        if j==p or c['r32'][j]<0 or c['err'][j]==c['err'][p]: continue
        ed=align(tp,c['toks'][j]); n=len(ed); jb=c['err'][j]<c['err'][p]
        cat='1_ton' if n==1 and ed[0][0]=='ton' else '1_autre' if n==1 else '2' if n==2 else '3+'
        mn=-1
        if cat=='1_ton':
            v=minority(btp,ed[0][1],_base_tone(ed[0][3] if jb else ed[0][2])[1]); mn=-1 if v is None else int(v)
        PR['cat'].append(cat); PR['mn'].append(mn); PR['jb'].append(jb)
        for cd in 'asp':
            d=decomp(c['ids_a'][j],c['lp_'+cd][j],c['ids_a'][p],c['lp_'+cd][p])
            for k in COMP: PR[cd+'_'+k].append(d[k])
        PR['nma'].append(d['nma']); PR['nmb'].append(d['nmb']); PR['q'].append(d['q']); PR['dlen'].append(len(c['ids_a'][j])-len(c['ids_a'][p]))
        PR['dctc'].append(c['ctc'][j]-c['ctc'][p]); PR['dlm'].append(c['lm'][j]-c['lm'][p]); PR['dcomb'].append(c['comb32'][j]-c['comb32'][p])
PR={k:np.array(v) for k,v in PR.items()}
for k in COMP: PR['ac_'+k]=PR['a_'+k]-PR['s_'+k]
for cd in ('a','s','p','ac'):
    PR[cd+'_modsuf']=PR[cd+'_mod']+PR[cd+'_suf']; PR[cd+'_tot']=sum(PR[cd+'_'+k] for k in COMP)
CAT=PR['cat']; MN=PR['mn']; JB=PR['jb'].astype(bool); SG=np.where(JB,1.0,-1.0); ONE=np.ones(len(CAT),bool)
CATS={'toutes':ONE,'1_ton':CAT=='1_ton','1_ton_bonne_minoritaire':(CAT=='1_ton')&(MN==1),'1_ton_bonne_majoritaire':(CAT=='1_ton')&(MN==0),'1_autre':CAT=='1_autre','2':CAT=='2','3+':CAT=='3+'}
def acc(d,m): return r1(100*np.where(d[m]==0,0.5,((d[m]>0)==JB[m]).astype(float)).mean()) if m.any() else None
def contrib(d,m): return r5((d[m]*SG[m]).mean()) if m.any() else None
D={'paires':{k:int(m.sum()) for k,m in CATS.items()},'alternative_meilleure_pct':{k:r1(100*JB[m].mean()) for k,m in CATS.items()}}
D['prefixe_ecart_max_abs']={cd:r5(np.abs(PR[cd+'_pref']).max()) for cd in 'asp'}
D['precision_bon_choix_pct']={}; D['contribution_moyenne_vers_bonne_hyp_nats']={}
for cd,nm in (('a','audio'),('s','silence'),('p','audio_permute'),('ac','acoustique_audio_moins_silence')):
    for k in ('mod','suf','eos','modsuf','tot'):
        D['precision_bon_choix_pct'][nm+'.'+k]={c:acc(PR[cd+'_'+k],m) for c,m in CATS.items()}
        D['contribution_moyenne_vers_bonne_hyp_nats'][nm+'.'+k]={c:contrib(PR[cd+'_'+k],m) for c,m in CATS.items()}
for k,nm in (('dctc','ctc_exact'),('dlm','kenlm'),('dcomb','fusion_faisceau_production')):
    D['precision_bon_choix_pct'][nm]={c:acc(PR[k],m) for c,m in CATS.items()}
EQM=PR['nma']==PR['nmb']; EQL=PR['dlen']==0
D['controles_longueur_tokenisation']=dict(
    pct_paires_meme_nb_jetons_zone_modifiee={c:r1(100*EQM[m].mean()) for c,m in CATS.items()},
    pct_paires_meme_longueur_totale={c:r1(100*EQL[m].mean()) for c,m in CATS.items()},
    pct_paires_avec_suffixe_commun={c:r1(100*(PR['q'][m]>0).mean()) for c,m in CATS.items()},
    precision_si_meme_nb_jetons_modifies={f:{c:acc(PR[f],m&EQM) for c,m in CATS.items()} for f in ('a_tot','a_mod','a_suf','s_tot','ac_tot','dcomb')},
    precision_si_meme_longueur_totale={f:{c:acc(PR[f],m&EQL) for c,m in CATS.items()} for f in ('a_tot','a_mod','a_suf','s_tot','ac_tot','dcomb')},
    precision_si_longueur_differente={f:{c:acc(PR[f],m&~EQL) for c,m in CATS.items()} for f in ('a_tot','s_tot','ac_tot','dcomb')})
agree=np.sign(PR['s_tot'])==np.sign(PR['ac_tot'])
D['accord_signe_silence_acoustique_pct']={c:r1(100*agree[m].mean()) for c,m in CATS.items()}
OUT=dict(mode=MODE,clips=len(CL),decomposition=D)
# ---------- reclassement ----------
N=len(CL); K=max(len(c['texts']) for c in CL); AR=np.arange(N)
def pad(key,fill=np.nan,dt=float):
    M=np.full((N,K),fill,dtype=dt)
    for i,c in enumerate(CL): M[i,:len(c[key])]=c[key]
    return M
ERR=pad('err'); R32=pad('r32',-1,int); R64=pad('r64',-1,int); WHR=pad('wh',-1,int); WHG=pad('whg',False,bool)
F={k:pad(k) for k in ('comb32','comb64','ctc','lm','nw','Wa','Ws','Wp')}; F['Wac']=F['Wa']-F['Ws']
P=R32>=0; E=R64>=0; U=P|(WHR>=0)|WHG
GEN=np.array([c['gen'] for c in CL]); Wt=np.array([c['w'] for c in CL]); P0=np.array([c['p0'] for c in CL]); MARG=np.array([c['margin'] for c in CL]); NP=np.array([c['np'] for c in CL])
TUNE=np.array([c['id'] in TID for c in CL]); EVAL=~TUNE
def comp(e,sel):
    o={}
    for g,gm in (('general',GEN),('religieux',~GEN)):
        m=sel&gm; o[g]=r5((Wt[m]*e[m]).sum()/Wt[m].sum()) if m.any() else None
    o['composite']=r5((o['general'] or 0)+0.5*(o['religieux'] or 0)); return o
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN
    return (EV[:,g]*Wt[g]).sum(1)/Wt[g].sum()+0.5*(EV[:,r]*Wt[r]).sum(1)/Wt[r].sum()
def pick(Sc,M): return np.where(M,Sc,-np.inf).argmax(1)
def omin(M): return np.where(M,ERR,np.inf).min(1)
rng=np.random.default_rng(A.seed)
IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(A.boot,len(IG)))]; BR=IR[rng.integers(0,len(IR),(A.boot,len(IR)))]
def bcomp(e): return (Wt[BG]*e[BG]).sum(1)/Wt[BG].sum(1)+0.5*(Wt[BR]*e[BR]).sum(1)/Wt[BR].sum(1)
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0)
    return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]; LAM=[0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5]; TAU=[0.5,1.0,2.0,3.0,5.0]
def build(c):
    Sc=F[c['beam']].copy() if 'beam' in c else F['ctc']+c['a']*F['lm']+c['b']*F['nw']
    for f,l in c['feat']: Sc=Sc+l*F[f]
    return Sc
def choose(c,M):
    ix=pick(build(c),M)
    return np.where(MARG<c['tau'],ix,P0) if 'tau' in c else ix
def fam(cb):
    o={'controle_ctc_kenlm_reregle':[{'a':a,'b':b,'feat':[]} for a,b in AB]}
    for nm,f in (('plus_whisper_audio','Wa'),('plus_whisper_silence','Ws'),('plus_whisper_audio_permute','Wp'),('plus_acoustique_audio_moins_silence','Wac')):
        o[nm]=[{'a':a,'b':b,'feat':[(f,l)]} for a,b in AB for l in LAM]
    o['plus_silence_et_acoustique_separes']=[{'a':a,'b':b,'feat':[('Ws',l1),('Wac',l2)]} for a,b in AB for l1 in LAM for l2 in LAM]
    if cb:
        o['score_faisceau_plus_audio']=[{'beam':cb,'feat':[('Wa',l)]} for l in LAM]
        o['score_faisceau_plus_audio_selectif']=[{'beam':cb,'feat':[('Wa',l)],'tau':t} for l in LAM for t in TAU]
    return o
e_prod=ERR[AR,P0]; r0=comp(e_prod,EVAL)['composite']; S4={}; TAB=[]
for X,(M,cb) in {'P_production_16hyp':(P,'comb32'),'E_faisceau64_32hyp':(E,'comb64'),'U_w2v16_plus_whisper8':(U,None)}.items():
    oc=comp(omin(M),EVAL)['composite']; res={'_reference':dict(production=comp(e_prod,EVAL),oracle=comp(omin(M),EVAL),ecart_oracle=r5(r0-oc))}; ectrl=None
    for nm,cfgs in fam(cb).items():
        IX=np.stack([choose(c,M) for c in cfgs]); EV=ERR[AR[None,:],IX]; b=int(np.argmin(compv(EV,TUNE))); oe=EV[b]; oi=IX[b]
        if nm=='controle_ctc_kenlm_reregle': ectrl=oe
        rc=comp(oe,EVAL); bp=boot(oe,e_prod); bc=boot(oe,ectrl) if nm!='controle_ctc_kenlm_reregle' else None
        res[nm]=dict(score=rc,delta_vs_production=r5(rc['composite']-r0),bootstrap_vs_production=bp,bootstrap_vs_controle=bc,config=cfgs[b],
            choix_different_pct=r1(100*(oi!=P0)[EVAL].mean()),hyp_hors_production_pct=r1(100*(~P[AR,oi])[EVAL].mean()),
            part_ecart_oracle_pct=r1(100*(r0-rc['composite'])/(r0-oc)) if r0>oc else None)
        TAB.append([X,nm,rc['composite'],r5(rc['composite']-r0),bp['ic95'][0],bp['ic95'][1],bc['delta_moy'] if bc else '',bc['ic95'][0] if bc else '',bc['ic95'][1] if bc else '',res[nm]['part_ecart_oracle_pct']])
    S4[X]=res
OUT['reclassement']=S4
OUT['marge_faisceau']={str(t):dict(pct_clips=r1(100*(MARG<t)[EVAL].mean()),hyp_moy=r1(NP[EVAL&(MARG<t)].mean()) if (EVAL&(MARG<t)).any() else None) for t in TAU}
OUT['hyp_moy_production']=r1(NP[EVAL].mean()); OUT['duree_s']=round(time.time()-t00)
json.dump(OUT,open(A.out,'w'),ensure_ascii=False,indent=1)
with open(A.out.replace('.json','.csv'),'w') as f:
    f.write('ensemble;methode;composite;delta_vs_production;ic95_bas;ic95_haut;delta_vs_controle;ic95c_bas;ic95c_haut;part_ecart_oracle_pct'+chr(10))
    for r in TAB: f.write(';'.join(str(v) for v in r)+chr(10))
print('PAIRES',json.dumps(D['paires']),'PREF',json.dumps(D['prefixe_ecart_max_abs']))
for k,v in D['precision_bon_choix_pct'].items(): print('ACC',k,json.dumps(v))
for k,v in D['contribution_moyenne_vers_bonne_hyp_nats'].items(): print('CONTRIB',k,json.dumps(v))
print('LONG',json.dumps(D['controles_longueur_tokenisation'],ensure_ascii=False))
print('ACCORD',json.dumps(D['accord_signe_silence_acoustique_pct']))
for r in TAB: print('TAB',r)
print('MARGE',json.dumps(OUT['marge_faisceau']),'hyp_moy',OUT['hyp_moy_production'])
print('FIN_SIGNAL',MODE,'clips',N,'duree',OUT['duree_s'])
