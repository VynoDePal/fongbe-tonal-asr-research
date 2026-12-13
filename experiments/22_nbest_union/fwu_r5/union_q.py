# Piste 3 hors ligne : union w2vclean + fwft4 INT8 a part d'audio croissante. Pour chaque part q fixee a priori, poids regles sur les
# 1000 clips de reglage, puis bootstrap apparie (2590 clips de test) face a union_wcl_fw4 (q = 0,5, diag_fwu3/union_sel.pkl).
# Usage : union_q.py base_nb base_lp base_sel fw_nb fw_lp ref_sel sortie.json rtf_second
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,json,time
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
BNB,BLP,BSEL,FNB,FLP,RSEL,OUTJ=sys.argv[1:8]; RTFKD=float(sys.argv[8])
if os.path.exists(OUTJ): sys.exit('sortie deja presente')
t0=time.time(); KMAX=16
def r5(v): return round(float(v),5)
K=pickle.load(open(BSEL,'rb')); RF=pickle.load(open(RSEL,'rb'))
ids=list(K['ids']); assert list(RF['ids'])==ids,'ordre different'
TUNE=np.asarray(K['TUNE']); EVAL=np.asarray(K['EVAL']); GEN=np.asarray(K['GEN']); W=np.asarray(K['W']); DU=np.asarray(K['DU'])
REF=np.asarray(RF['best_e']); BASE=np.asarray(K['eprod'])
def ldnb(f):
    D=pickle.load(open(f,'rb')); return D['vocab'],{x['id']:x for x in D['items']}
def ldlp(f):
    D=pickle.load(open(f,'rb')); return D['vocab'],{x['id']:x['lp'] for x in D['items']}
VA,NA=ldnb(BNB); VF,NF=ldnb(FNB); _,LA=ldlp(BLP); _,LF=ldlp(FLP)
assert VA==VF; SYM={s:i for i,s in enumerate(VA)}
def exact(lp,texts):
    lp64=torch.log_softmax(torch.from_numpy(lp.astype(np.float32)).double(),-1)
    tid=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(tid); T,V=lp64.shape
    L=max(1,max(len(s) for s in tid)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(tid):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in tid],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def top(x): return sorted([h for h in x['hyps'] if h.get('rank32') is not None and h['rank32']>=0],key=lambda h:h['rank32'])[:KMAX]
def job(j):
    i=ids[j]; a=NA[i]; f=NF[i]; R=tokens(a['ref'],False); texts=[]; info={}
    for h in top(a)+top(f):
        if h['text'] not in info: texts.append(h['text']); info[h['text']]=h
    comb=[h['comb32'] for h in top(a)]
    return j,dict(err=[_distance(R,tokens(t,False))/max(1,len(R)) for t in texts],ca=exact(LA[i],texts),cf=exact(LF[i],texts),
        lm=[info[t]['lmU'] for t in texts],nw=[float(len(t.split())) for t in texts],marg=(comb[0]-comb[1]) if len(comb)>1 else 1e9)
with Pool(10) as p: RES=dict(p.map(job,range(len(ids)),chunksize=8))
N=len(ids); Kx=max(len(RES[j]['err']) for j in range(N)); AR=np.arange(N)
def pad(k,fill=np.nan):
    M=np.full((N,Kx),fill)
    for j in range(N): v=RES[j][k]; M[j,:len(v)]=v
    return M
ERR=pad('err'); CA=pad('ca'); CF=pad('cf'); LM=pad('lm'); NW=pad('nw',0.0); VALID=~np.isnan(ERR)
U=-np.array([RES[j]['marg'] for j in range(N)]); EP=ERR[:,0]
assert np.abs(EP-BASE).max()<1e-9
def comp(e,sel):
    g=sel&GEN; r=sel&~GEN; a=(W[g]*e[g]).sum()/W[g].sum(); b=(W[r]*e[r]).sum()/W[r].sum(); return r5(a+0.5*b)
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN
    return (EV[:,g]*W[g]).sum(1)/W[g].sum()+0.5*(EV[:,r]*W[r]).sum(1)/W[r].sum()
rng=np.random.default_rng(20261130); IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bc(e1)-bc(e0)
    return dict(delta=r5(comp(e1,EVAL)-comp(e0,EVAL)),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),3),
        ameliores_pct=round(100*float((e1<e0-1e-12)[EVAL].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[EVAL].mean()),1))
CFG=[dict(wF=w,a=a,b=b) for w in (0.25,0.5,0.75,1.0,1.5,2.0) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]
EVALL=np.stack([ERR[AR,np.where(VALID,np.nan_to_num(CA+c['wF']*CF+c['a']*LM+c['b']*NW,nan=-1e18),-np.inf).argmax(1)] for c in CFG])
def thr_q(q):
    it=np.where(TUNE)[0]; o=it[np.argsort(-U[it])]; cf=np.cumsum(DU[o])/DU[it].sum(); return U[o[min(int(np.searchsorted(cf,q)),len(o)-1)]]
print('REF union_wcl_fw4 reglage',comp(REF,TUNE),'test',comp(REF,EVAL),flush=True)
OUT=[]
for q in (0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.9,1.0):
    gate=U>=thr_q(q) if q<1 else np.ones(N,bool)
    EG=np.where(gate[None,:],EVALL,EP[None,:]); b=int(np.argmin(compv(EG,TUNE))); e=np.where(gate,EVALL[b],EP)
    ft=float(DU[gate&TUNE].sum()/DU[TUNE].sum())
    r=dict(q=q,cfg=CFG[b],part_reglage=round(ft,3),surcout_rtf_vs_q05=round((RTFKD+0.08)*(ft-0.5),3),reglage=comp(e,TUNE),test=comp(e,EVAL),vs_union_wcl_fw4=boot(e,REF))
    OUT.append(r); print('Q',json.dumps(r),flush=True)
json.dump(OUT,open(OUTJ,'w'),indent=1)
print('FIN %.0fs'%(time.time()-t0),flush=True)
