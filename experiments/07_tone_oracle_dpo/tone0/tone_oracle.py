# Etape 0 : oracle tonal sur le N-best avg70 (validation, KenLM A_5, faisceau 32 -> 16), sans entrainement.
# Variantes tonales = hypotheses du N-best dont les lettres sont identiques a l'hypothese choisie (tons seuls differents).
# References : production (Top 1) et systeme A (verification XLS-R INT8, marge <= 0.457, a 0.5, b 0.5, lam 0.3).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,json,pickle,math,argparse,time,unicodedata,collections
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ap=argparse.ArgumentParser()
ap.add_argument('--nb',default=S+'/diag_wnb/nb_all_avg70.pkl'); ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl')
ap.add_argument('--xlsr',default=S+'/lm/val_logprobs_xlsr_ext_int8.pkl'); ap.add_argument('--margin',type=float,default=0.45702280932724904)
ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=12)
A=ap.parse_args(); t0=time.time()
TONES={chr(c) for c in (0x300,0x301,0x302,0x304,0x30C)}
def skel(t): return ' '.join(''.join(c for c in unicodedata.normalize('NFD',t) if c not in TONES).split())
def r5(v): return round(float(v),5)
NB=pickle.load(open(A.nb,'rb')); VOC=NB['vocab']; SYM={s:i for i,s in enumerate(VOC)}; ITEMS=NB['items']; del NB
TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}
D=pickle.load(open(A.xlsr,'rb')); assert D['vocab']==VOC; LPX={x['id']:x['lp'] for x in D['items']}; del D
SEL=[]
for x in ITEMS:
    if not tokens(x['ref'],False) or x['id'] not in LPX: continue
    H=sorted([h for h in x['hyps'] if h.get('rank32',-1)>=0],key=lambda h:h['rank32'])
    if not H or H[0]['rank32']!=0: continue
    SEL.append((x,H))
JOBS=[(LPX[x['id']],[h['text'] for h in H]) for x,H in SEL]
def exact(lp64,texts):
    sq=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(sq); T,V=lp64.shape
    L=max(1,max(len(s) for s in sq)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(sq):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in sq],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def xjob(j):
    lp,texts=JOBS[j]; return exact(torch.log_softmax(torch.from_numpy(lp.astype(np.float32)).double(),-1),texts)
with Pool(A.procs) as p: XS=p.map(xjob,range(len(JOBS)),chunksize=8)
del LPX,JOBS
print('clips',len(SEL),'scores XLS-R %.0fs'%(time.time()-t0),flush=True)
recs=[]; pairs=collections.Counter(); ex=[]
for (x,H),xs in zip(SEL,XS):
    R=tokens(x['ref'],False); n=len(R); Rs=tokens(skel(x['ref']),False)
    T=[h['text'] for h in H]; E=np.array([_distance(R,tokens(t,False))/n for t in T])
    ctc=np.array([h['ctc'] for h in H]); lm=np.array([h['lmU'] for h in H]); nw=np.array([float(h['nw']) for h in H]); X=np.array(xs,dtype=float); comb=np.array([h['comb32'] for h in H])
    s=np.sort(comb)[::-1]; marg=s[0]-s[1] if len(s)>1 else 1e9
    base=ctc+0.5*lm+0.5*nw
    c=int(np.argmax(base+0.3*X)) if marg<=A.margin else 0
    sk=[skel(t) for t in T]
    vt=[i for i in range(len(T)) if sk[i]==sk[0]]; va=[i for i in range(len(T)) if sk[i]==sk[c]]
    Hc=tokens(T[c],False); Hs=tokens(skel(T[c]),False)
    ceil=min(_distance(Rs,Hs)/n,E[c])
    b=min(va,key=lambda i:(E[i],i))
    if len(ex)<3: ex.append(dict(ref=R[:10],ref_sans_ton=Rs[:10],hyp=Hc[:10]))
    tone_ok=(Hs==Rs)
    if tone_ok and len(Hc)==n:
        for r,h in zip(R,Hc):
            if r!=h: pairs[r+' -> '+h]+=1
    recs.append(dict(gen=x['group']=='general',tune=x['id'] in TID,w=math.sqrt(n),e_prod=E[0],e_A=E[c],e_or16=E.min(),e_ton_prod=E[vt].min(),e_ton_A=E[va].min(),e_ceil=ceil,
        nvar=len(va),better=bool(E[b]<E[c]-1e-12),ctc_b=bool(ctc[b]>ctc[c]),lm_b=bool(lm[b]>lm[c]),x_b=bool(X[b]>X[c]),base_b=bool(base[b]>base[c]),rank_b=int(H[b]['rank32']),
        tone_only=bool(tone_ok and E[c]>1e-12),gated=bool(marg<=A.margin),BASE=base[va],XV=X[va],EV=E[va]))
N=len(recs); GEN=np.array([r['gen'] for r in recs]); TUNE=np.array([r['tune'] for r in recs]); EVAL=~TUNE; W=np.array([r['w'] for r in recs])
def col(k): return np.array([r[k] for r in recs],dtype=float)
def comp(e,m):
    g=m&GEN; q=m&~GEN; a=(W[g]*e[g]).sum()/W[g].sum(); b=(W[q]*e[q]).sum()/W[q].sum()
    return dict(general=r5(a),religieux=r5(b),composite=r5(a+0.5*b))
rng=np.random.default_rng(20261130); IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bc(e1)-bc(e0); return dict(delta=r5(comp(e1,EVAL)['composite']-comp(e0,EVAL)['composite']),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
OUT=dict(clips=N,reglage=int(TUNE.sum()),test=int(EVAL.sum()),exemples_tokens=ex)
for k,lab in (('e_prod','production_top1'),('e_A','systeme_A'),('e_ton_prod','oracle_tonal_vs_production'),('e_ton_A','oracle_tonal_vs_systeme_A'),('e_or16','oracle16_complet'),('e_ceil','plafond_tons_parfaits_systeme_A')):
    OUT[lab]=dict(reglage=comp(col(k),TUNE),test=comp(col(k),EVAL))
eA=col('e_A'); eT=col('e_ton_A'); eO=col('e_or16')
t=EVAL
OUT['part_ecart_oracle16_tonal']=r5((comp(eA,t)['composite']-comp(eT,t)['composite'])/max(1e-9,comp(eA,t)['composite']-comp(eO,t)['composite']))
OUT['clips_test']=dict(variantes_tonales_moy=r5(col('nvar')[t].mean()),avec_au_moins_une_variante=r5((col('nvar')[t]>1).mean()),
    meilleure_variante_tonale_existe=r5(col('better')[t].mean()),erreurs_uniquement_tonales=r5(col('tone_only')[t].mean()),dans_la_porte_xlsr=r5(col('gated')[t].mean()))
bm=col('better').astype(bool)&t
OUT['quand_une_meilleure_variante_existe']=dict(clips=int(bm.sum()),ctc_la_prefere=r5(col('ctc_b')[bm].mean()),kenlm_la_prefere=r5(col('lm_b')[bm].mean()),xlsr_la_prefere=r5(col('x_b')[bm].mean()),
    score_base_la_prefere=r5(col('base_b')[bm].mean()),rang_median=float(np.median(col('rank_b')[bm])) if bm.any() else None,dans_la_porte_xlsr=r5(col('gated')[bm].mean()))
LAM=[0.0,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0,5.0]; AL=[0.0,0.5,1.0]
cands=[]
for al in AL:
    for lam in LAM:
        e=np.array([r['EV'][int(np.argmax(al*r['BASE']+lam*r['XV']))] if (al>0 or lam>0) else r['e_A'] for r in recs])
        cands.append(((al,lam),e))
cfg,eb=min(cands,key=lambda z:comp(z[1],TUNE)['composite'])
OUT['selecteur_tonal_xlsr_tous_clips']=dict(config=dict(poids_base=cfg[0],lam_xlsr=cfg[1]),reglage=comp(eb,TUNE),test=comp(eb,EVAL),vs_systeme_A=boot(eb,eA))
OUT['confusions_tonales_top']=pairs.most_common(25)
print(json.dumps(OUT,ensure_ascii=False,indent=1,default=str),flush=True)
json.dump(OUT,open(A.out,'w'),indent=1,ensure_ascii=False,default=str)
print('FIN_TON0 %.0fs'%(time.time()-t0),flush=True)
