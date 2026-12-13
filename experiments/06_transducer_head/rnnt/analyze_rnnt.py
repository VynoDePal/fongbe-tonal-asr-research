# Analyse de l'essai hybride CTC + transducteur sur avg70 (validation : 1000 clips de reglage, 2590 de test, bootstrap apparie).
# 1. Glouton : CTC avg70, CTC A (controle), CTC B (hybride), transducteur B.
# 2. Reclassement du N-best avg70 (KenLM A_5, faisceau 32 -> 16) par le score RNN-T de B, seul ou en plus de la verification XLS-R (systeme A).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,json,pickle,math,argparse,time
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ap=argparse.ArgumentParser()
ap.add_argument('--runA',required=True); ap.add_argument('--runB',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--nb',default=S+'/diag_wnb/nb_all_avg70.pkl'); ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl')
ap.add_argument('--lp-avg70',default=S+'/lm/val_logprobs_w2vavg70.pkl'); ap.add_argument('--xlsr',default=S+'/lm/val_logprobs_xlsr_ext_int8.pkl')
ap.add_argument('--procs',type=int,default=12); ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261130)
ap.add_argument('--margin',type=float,default=0.45702280932724904)
A=ap.parse_args(); t0=time.time()
def r5(v): return round(float(v),5)
NB=pickle.load(open(A.nb,'rb')); VOC=NB['vocab']; SYM={s:i for i,s in enumerate(VOC)}; NBL=NB['items']; del NB
TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}
def ctc_greedy(lp):
    s=[]; prev=-1
    for t in lp.argmax(-1).tolist():
        if t!=prev and t!=0: s.append(VOC[t])
        prev=t
    return ' '.join(''.join(s).split())
def load_lp(f):
    D=pickle.load(open(f,'rb')); assert D['vocab']==VOC, f; return {x['id']:x['lp'] for x in D['items']}
GR={}
for name,f in (('ctc_avg70',A.lp_avg70),('ctc_A',A.runA+'/val_lp.pkl'),('ctc_B',A.runB+'/val_lp.pkl')):
    L=load_lp(f); GR[name]={i:ctc_greedy(v.astype(np.float32)) for i,v in L.items()}; del L
RB=pickle.load(open(A.runB+'/rnnt_val.pkl','rb')); GR['rnnt_B']={i:v['greedy'] for i,v in RB.items()}
LPX=load_lp(A.xlsr)
sel=[x for x in NBL if all(x['id'] in g for g in GR.values()) and x['id'] in LPX and tokens(x['ref'],False) and any(h.get('rank32',-1)==0 for h in x['hyps'])]
ids=[x['id'] for x in sel]; HY=[[h for h in x['hyps'] if h.get('rank32',-1)>=0] for x in sel]
JOBS=[(LPX[i],[h['text'] for h in H]) for i,H in zip(ids,HY)]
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
del LPX, JOBS
N=len(ids); K=max(len(H) for H in HY); AR=np.arange(N)
def pad(vals,fill=np.nan,dt=float):
    M=np.full((N,K),fill,dtype=dt)
    for j,v in enumerate(vals): M[j,:len(v)]=v
    return M
RF=[tokens(x['ref'],False) for x in sel]
ERR=pad([[_distance(R,tokens(h['text'],False))/len(R) for h in H] for R,H in zip(RF,HY)])
R32=pad([[h['rank32'] for h in H] for H in HY],-1,int)
COMB=pad([[h['comb32'] for h in H] for H in HY]); CTC=pad([[h['ctc'] for h in H] for H in HY]); LM=pad([[h['lmU'] for h in H] for H in HY]); NW=pad([[float(h['nw']) for h in H] for H in HY],0.0)
X=pad(XS); RN=pad([[RB[i]['hyps'].get(h['text'],np.nan) for h in H] for i,H in zip(ids,HY)])
P=R32>=0; P0=np.argmax(R32==0,axis=1); EPROD=ERR[AR,P0]
miss=float(np.isnan(RN[P]).mean())
RNF=np.where(np.isnan(RN),-1e4,RN); XF=np.where(np.isnan(X),-1e4,X)
GEN=np.array([x['group']=='general' for x in sel]); W=np.array([math.sqrt(len(R)) for R in RF])
TUNE=np.array([i in TID for i in ids]); EVAL=~TUNE
C=np.where(P,COMB,-np.inf); srt=-np.sort(-C,axis=1); MARGIN=np.where(np.isfinite(srt[:,1]),srt[:,0]-srt[:,1],1e9)
GATE={'tous':np.ones(N,bool),'marge':MARGIN<=A.margin}
print('clips',N,'reglage',int(TUNE.sum()),'test',int(EVAL.sum()),'hyp_max',K,'scores_rnnt_manquants %.4f'%miss,'part_marge_test %.3f'%float(GATE['marge'][EVAL].mean()),'%.0fs'%(time.time()-t0),flush=True)
def comp(e,sel_):
    g=sel_&GEN; r=sel_&~GEN; x=(W[g]*e[g]).sum()/W[g].sum(); y=(W[r]*e[r]).sum()/W[r].sum()
    return dict(general=r5(x),religieux=r5(y),composite=r5(x+0.5*y))
rng=np.random.default_rng(A.seed); IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(A.boot,len(IG)))]; BR=IR[rng.integers(0,len(IR),(A.boot,len(IR)))]
def bcomp(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0)
    return dict(delta=r5(comp(e1,EVAL)['composite']-comp(e0,EVAL)['composite']),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4),
        ameliores_pct=round(100*float((e1<e0-1e-12)[EVAL].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[EVAL].mean()),1))
def pick(Sc): return np.where(P,np.nan_to_num(Sc,nan=-1e18),-np.inf).argmax(1)
def run(Sc,gate): return np.where(gate,ERR[AR,pick(Sc)],EPROD)
OUT=dict(clips=N,reglage=int(TUNE.sum()),test=int(EVAL.sum()),scores_rnnt_manquants=miss)
GE={n:np.array([_distance(R,tokens(GR[n][i],False))/len(R) for i,R in zip(ids,RF)]) for n in GR}
OUT['glouton']={n:dict(reglage=comp(e,TUNE),test=comp(e,EVAL)) for n,e in GE.items()}
OUT['glouton_bootstrap']={'rnnt_B_vs_ctc_avg70':boot(GE['rnnt_B'],GE['ctc_avg70']),'rnnt_B_vs_ctc_B':boot(GE['rnnt_B'],GE['ctc_B']),'rnnt_B_vs_ctc_A':boot(GE['rnnt_B'],GE['ctc_A']),
    'ctc_B_vs_ctc_A':boot(GE['ctc_B'],GE['ctc_A']),'ctc_A_vs_ctc_avg70':boot(GE['ctc_A'],GE['ctc_avg70']),'ctc_B_vs_ctc_avg70':boot(GE['ctc_B'],GE['ctc_avg70'])}
OUT['kenlm_production_avg70']=dict(reglage=comp(EPROD,TUNE),test=comp(EPROD,EVAL))
def basev(ab): return COMB if ab is None else CTC+ab[0]*LM+ab[1]*NW
eXA=run(basev((0.5,0.5))+0.3*XF,GATE['marge'])
OUT['systeme_A_xlsr']=dict(reglage=comp(eXA,TUNE),test=comp(eXA,EVAL),vs_avg70=boot(eXA,EPROD))
LR=[0.0,0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0]; AB=[(x,y) for x in (0.25,0.5,0.75,1.0) for y in (0.0,0.5,1.0,2.0)]
FAM={}
c=[]
for gn,g in GATE.items():
    for ab in [None]+AB:
        bv=basev(ab)
        for lr in LR: c.append((dict(porte=gn,base='faisceau' if ab is None else dict(a=ab[0],b=ab[1]),lam_rnnt=lr),run(bv+lr*RNF,g)))
FAM['rnnt_seul']=c
c=[]
for gn,g in GATE.items():
    for lr in LR: c.append((dict(porte=gn,systeme_A=True,lam_rnnt=lr),run(basev((0.5,0.5))+0.3*XF+lr*RNF,g)))
FAM['rnnt_ajoute_au_systeme_A']=c
c=[]
for gn,g in GATE.items():
    for ab in AB:
        bv=basev(ab)
        for lx in (0.3,0.5,1.0,2.0):
            for lr in LR: c.append((dict(porte=gn,a=ab[0],b=ab[1],lam_xlsr=lx,lam_rnnt=lr),run(bv+lx*XF+lr*RNF,g)))
FAM['combinaison_reglee']=c
for fam,cands in FAM.items():
    cfg,e=min(cands,key=lambda z: comp(z[1],TUNE)['composite'])
    OUT[fam]=dict(config=cfg,candidats=len(cands),reglage=comp(e,TUNE),test=comp(e,EVAL),vs_avg70=boot(e,EPROD),vs_systeme_A=boot(e,eXA))
OUT['courbe_rnnt_seul_faisceau_tous']={str(lr):comp(run(COMB+lr*RNF,GATE['tous']),EVAL)['composite'] for lr in LR}
OUT['courbe_rnnt_systeme_A']={str(lr):comp(run(basev((0.5,0.5))+0.3*XF+lr*RNF,GATE['marge']),EVAL)['composite'] for lr in LR}
json.dump(OUT,open(A.out,'w'),indent=1,ensure_ascii=False,default=str)
for n,v in OUT['glouton'].items(): print('GLOUTON',n,json.dumps(v),flush=True)
print('GLOUTON_BOOT',json.dumps(OUT['glouton_bootstrap']),flush=True)
print('PRODUCTION',json.dumps(OUT['kenlm_production_avg70']),flush=True)
print('SYSTEME_A',json.dumps(OUT['systeme_A_xlsr']),flush=True)
for fam in FAM: print('CHOIX',fam,json.dumps(OUT[fam],default=str),flush=True)
print('COURBES',json.dumps(OUT['courbe_rnnt_seul_faisceau_tous']),json.dumps(OUT['courbe_rnnt_systeme_A']),flush=True)
print('FIN_ANALYSE %.0fs'%(time.time()-t0),flush=True)
