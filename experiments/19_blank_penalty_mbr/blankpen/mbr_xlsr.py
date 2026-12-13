# MBR + verification XLS-R sur le N-best a3h + AJ_5. Memes hypotheses (rank32>=0) et meme filtre par marge que la production
# (sel_avg70_v.py), donc meme RTF. Score = ctc + a*lmU + b*nw + lam*XLSR_exact ; MBR : p ~ exp(score/T), risque = distance syllabique.
# T=0 signifie argmax (= production). Reglage sur TUNE, test sur EVAL, bootstrap apparie contre best_e (production a3h+XLS-R).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,json,math,time
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
O='diag_mbrx'
t0=time.time()
D=pickle.load(open('lm/val_logprobs_xlsr_ext_int8.pkl','rb')); VOC=D['vocab']; LP={x['id']:x['lp'] for x in D['items']}; del D
NBD=pickle.load(open('diag_avgsc/nb_avgsc3h.pkl','rb')); assert NBD['vocab']==VOC; NB={x['id']:x for x in NBD['items']}; del NBD
SEL=pickle.load(open('diag_avgsc/sel_avgsc3h.pkl','rb')); ids=SEL['ids']
SYM={s:i for i,s in enumerate(VOC)}
def exact(lp64,texts):
    q=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(q); T,V=lp64.shape
    L=max(1,max(len(s) for s in q)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(q):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in q],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
A_=(0.25,0.5,1.0); B_=(0.0,1.0,2.0); L_=(0.5,1.0,1.5,2.0); T_=(0.0,1.0,2.0,4.0,8.0)
def pick(sc,Dn,eh,T):
    if T==0: return float(eh[int(np.argmax(sc))])
    z=sc/T; z=z-z.max(); p=np.exp(z); p/=p.sum(); return float(eh[int(np.argmin(Dn@p))])
def job(i):
    x=NB[ids[i]]; R=tokens(x['ref'],False)
    H=[h for h in x['hyps'] if h.get('rank32',-1)>=0]
    if not R or not H: return None
    texts=[h['text'] for h in H]; toks=[tokens(t,False) for t in texts]; n=len(H)
    eh=np.array([_distance(R,t)/len(R) for t in toks])
    Dm=np.zeros((n,n))
    for a in range(n):
        for b in range(a+1,n):
            d=_distance(toks[a],toks[b]); Dm[a,b]=Dm[b,a]=d
    Lh=np.array([max(len(t),1) for t in toks]); Dn=Dm/Lh[None,:]
    ctc=np.array([h['ctc'] for h in H],float); lm=np.array([h['lmU'] for h in H],float); nw=np.array([float(h['nw']) for h in H])
    comb=np.array([h['comb32'] for h in H],float); r32=np.array([h['rank32'] for h in H])
    lp=LP.get(x['id'])
    kd=exact(torch.log_softmax(torch.from_numpy(lp.astype(np.float32)).double(),-1),texts) if lp is not None else np.full(n,np.nan)
    cs=np.sort(comb)[::-1]; margin=float(cs[0]-cs[1]) if n>1 else 1e9
    r0=float(eh[int(np.argmax(r32==0))])
    og={}; ou={}
    for a in A_:
        for b in B_:
            base=ctc+a*lm+b*nw
            for T in T_:
                ou[(a,b,T)]=pick(base,Dn,eh,T)
                for l in L_:
                    sc=base+l*kd; sc=np.where(np.isfinite(sc),sc,-1e18)
                    og[(a,b,l,T)]=pick(sc,Dn,eh,T)
    return margin,r0,float(eh.min()),og,ou
with Pool(14) as p: RS=p.map(job,range(len(ids)),chunksize=8)
assert all(r is not None for r in RS)
print('calcul %.0fs'%(time.time()-t0),flush=True)
W=SEL['W']; G=SEL['GEN']; TU=SEL['TUNE']; EV=SEL['EVAL']; m=W>0; prod=SEL['best_e']
MG=np.array([r[0] for r in RS]); R0=np.array([r[1] for r in RS]); OR=np.array([r[2] for r in RS])
def comp(e,M):
    M=M&m; g=M&G; r=M&~G
    a=float((W[g]*e[g]).sum()/W[g].sum()); b=float((W[r]*e[r]).sum()/W[r].sum()); return dict(general=round(a,5),religieux=round(b,5),composite=round(a+0.5*b,5))
rng=np.random.default_rng(20261130)
IG=np.where(EV&m&G)[0]; IR=np.where(EV&m&~G)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bc(e1)-bc(e0); M=EV&m
    return dict(delta=round(comp(e1,EV)['composite']-comp(e0,EV)['composite'],5),ic95=[round(float(np.percentile(d,2.5)),5),round(float(np.percentile(d,97.5)),5)],p_aucun_gain=round(float((d>=0).mean()),4),ameliores_pct=round(100*float((e1<e0-1e-12)[M].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[M].mean()),1))
RES={}
for thr in (0.897,0.45702280932724904):
    gate=MG<=thr
    rep=np.where(gate,np.array([r[3][(1.0,2.0,1.5,0.0)] for r in RS]),R0)
    print('SEUIL',thr,'part_clips',round(float(gate.mean()),3),'repro_prod_identique_pct',round(100*float((np.abs(rep-prod)<1e-12).mean()),2),'repro_test',comp(rep,EV)['composite'],flush=True)
thr=0.897; gate=MG<=thr
RES['prod']=dict(reglage=comp(prod,TU),test=comp(prod,EV)); RES['rang0']=dict(test=comp(R0,EV)); RES['oracle']=dict(test=comp(OR,EV))
best=None; bestarg=None
for key in RS[0][3]:
    e=np.where(gate,np.array([r[3][key] for r in RS]),R0); t=comp(e,TU)['composite']
    if key[3]==0.0:
        if bestarg is None or t<bestarg[0]: bestarg=(t,key,e)
    elif best is None or t<best[0]: best=(t,key,e)
RES['argmax_reregle']=dict(config=list(bestarg[1]),reglage=bestarg[0],test=comp(bestarg[2],EV),boot_vs_prod=boot(bestarg[2],prod))
RES['mbr_xlsr_filtre']=dict(config=list(best[1]),reglage=best[0],test=comp(best[2],EV),boot_vs_prod=boot(best[2],prod))
eg=np.array([r[3][best[1]] for r in RS]); bu=None
for key in RS[0][4]:
    if key[2]==0.0: continue
    e=np.where(gate,eg,np.array([r[4][key] for r in RS])); t=comp(e,TU)['composite']
    if bu is None or t<bu[0]: bu=(t,key,e)
RES['mbr_xlsr_plus_mbr_hors_filtre']=dict(config_hors=list(bu[1]),reglage=bu[0],test=comp(bu[2],EV),boot_vs_prod=boot(bu[2],prod))
for k,v in RES.items(): print('RES',k,json.dumps(v,ensure_ascii=False),flush=True)
json.dump(RES,open(O+'/mbrx.json','w'),indent=1,ensure_ascii=False)
np.save(O+'/e_mbrx.npy',best[2]); np.save(O+'/e_mbrx_u.npy',bu[2])
print('FIN %.0fs'%(time.time()-t0),flush=True)
