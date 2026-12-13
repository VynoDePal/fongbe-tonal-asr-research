# Choix sur l'union des N-best d'un modele de base + d'un second modele (KenLM AJ_5, faisceau 32 -> 16 chacun).
# Score = CTC_base + wF x CTC_second + a x KenLM + b x nb_mots. Le second modele n'intervient que sur les tranches ou la marge du
# faisceau de base est faible. La part d'audio retraitee est choisie sur les 1000 clips de reglage sous un budget de cout :
# (rtf_encodeur_second + decode) x part_audio_reglage <= budget. Reglage des poids sur le reglage, bootstrap sur les 2590 clips de test.
# Usage : union_sel4.py base_nb base_lp base_sel_pkl fw_nb fw_lp sortie.json sel_export.json rtf_second budget [decode]
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,json,time
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
BNB,BLP,BSEL,FNB,FLP,OUTJ,SELJ=sys.argv[1:8]; RTFKD=float(sys.argv[8]); BUDGET=float(sys.argv[9]); DEC=float(sys.argv[10]) if len(sys.argv)>10 else 0.08
for p in (OUTJ,SELJ):
    if os.path.exists(p): sys.exit('sortie deja presente : '+p)
t0=time.time(); KMAX=16
def r5(v): return round(float(v),5)
K=pickle.load(open(BSEL,'rb'))
ids=list(K['ids']); TUNE=np.asarray(K['TUNE']); EVAL=np.asarray(K['EVAL']); GEN=np.asarray(K['GEN']); W=np.asarray(K['W']); DU=np.asarray(K['DU'])
REF_BEST=np.asarray(K['best_e']); BASE=np.asarray(K['eprod'])
def ldnb(f):
    D=pickle.load(open(f,'rb')); return D['vocab'],{x['id']:x for x in D['items']}
def ldlp(f):
    D=pickle.load(open(f,'rb')); return D['vocab'],{x['id']:x['lp'] for x in D['items']}
VA,NA=ldnb(BNB); VF,NF=ldnb(FNB); VLA,LA=ldlp(BLP); VLF,LF=ldlp(FLP)
assert VA==VF==VLA==VLF,'vocabulaires differents'
VOC=VA; SYM={s:i for i,s in enumerate(VOC)}
miss=[i for i in ids if i not in NA or i not in NF or i not in LA or i not in LF]
assert not miss,('clips absents',len(miss))
def exact(lp,texts):
    lp64=torch.log_softmax(torch.from_numpy(lp.astype(np.float32)).double(),-1)
    tid=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(tid); T,V=lp64.shape
    L=max(1,max(len(s) for s in tid)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(tid):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in tid],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def top(x):
    return sorted([h for h in x['hyps'] if h.get('rank32') is not None and h['rank32']>=0],key=lambda h:h['rank32'])[:KMAX]
def job(j):
    i=ids[j]; a=NA[i]; f=NF[i]; R=tokens(a['ref'],False)
    texts=[]; info={}
    for h in top(a)+top(f):
        if h['text'] not in info: texts.append(h['text']); info[h['text']]=h
    ca=exact(LA[i],texts); cf=exact(LF[i],texts)
    err=[_distance(R,tokens(t,False))/max(1,len(R)) for t in texts]
    comb=[h['comb32'] for h in top(a)]
    marg=(comb[0]-comb[1]) if len(comb)>1 else 1e9
    return j,dict(err=err,ca=ca,cf=cf,lm=[info[t]['lmU'] for t in texts],nw=[float(len(t.split())) for t in texts],marg=marg)
with Pool(12) as p: RES=dict(p.map(job,range(len(ids)),chunksize=8))
N=len(ids); Kx=max(len(RES[j]['err']) for j in range(N)); AR=np.arange(N)
def pad(k,fill=np.nan):
    M=np.full((N,Kx),fill)
    for j in range(N): v=RES[j][k]; M[j,:len(v)]=v
    return M
ERR=pad('err'); CA=pad('ca'); CF=pad('cf'); LM=pad('lm'); NW=pad('nw',0.0); VALID=~np.isnan(ERR)
MARG=np.array([RES[j]['marg'] for j in range(N)])
EP=ERR[:,0]
print('CLIPS',N,'hyp_union_moy %.2f'%VALID.sum(1).mean(),'%.0fs'%(time.time()-t0),flush=True)
print('CONTROLE top1 base == reference : ecart max %.2e'%np.abs(EP-BASE).max(),flush=True)
assert np.abs(EP-BASE).max()<1e-9
def comp(e,sel):
    g=sel&GEN; r=sel&~GEN; a=(W[g]*e[g]).sum()/W[g].sum(); b=(W[r]*e[r]).sum()/W[r].sum()
    return dict(general=r5(a),religieux=r5(b),composite=r5(a+0.5*b))
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN
    return (EV[:,g]*W[g]).sum(1)/W[g].sum()+0.5*(EV[:,r]*W[r]).sum(1)/W[r].sum()
rng=np.random.default_rng(20261130); IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(1000,len(IG)))]; BR=IR[rng.integers(0,len(IR),(1000,len(IR)))]
def bc(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bc(e1)-bc(e0)
    return dict(delta=r5(comp(e1,EVAL)['composite']-comp(e0,EVAL)['composite']),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4),
        ameliores_pct=round(100*float((e1<e0-1e-12)[EVAL].mean()),1),degrades_pct=round(100*float((e1>e0+1e-12)[EVAL].mean()),1))
WF=[0.25,0.5,0.75,1.0,1.5,2.0]; AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]
CFG=[dict(wF=w,a=a,b=b) for w in WF for a,b in AB]
EVALL=[]
for c in CFG:
    Sc=np.where(VALID,np.nan_to_num(CA+c['wF']*CF+c['a']*LM+c['b']*NW,nan=-1e18),-np.inf)
    EVALL.append(ERR[AR,Sc.argmax(1)])
EVALL=np.stack(EVALL)
U=-MARG
def thr_q(q):
    it=np.where(TUNE)[0]; o=it[np.argsort(-U[it])]; cf=np.cumsum(DU[o])/DU[it].sum(); return U[o[min(int(np.searchsorted(cf,q)),len(o)-1)]]
def run(q):
    gate=U>=thr_q(q) if q<1 else np.ones(N,bool)
    EG=np.where(gate[None,:],EVALL,EP[None,:]); b=int(np.argmin(compv(EG,TUNE))); e=np.where(gate,EVALL[b],EP)
    ft=float(DU[gate&TUNE].sum()/DU[TUNE].sum()); fe=float(DU[gate&EVAL].sum()/DU[EVAL].sum())
    return dict(part_cible=q,config=CFG[b],marge_max=(float(-thr_q(q)) if q<1 else 1e9),part_audio_reglage=round(ft,3),part_audio_test=round(fe,3),
        cout=round((RTFKD+DEC)*ft,3),score_reglage=comp(e,TUNE),score_test=comp(e,EVAL),vs_base_xlsr=boot(e,REF_BEST),vs_base_seul=boot(e,BASE)),e
OUT=dict(base_nb=BNB,nb=FNB,lp=FLP,rtf_second=RTFKD,budget=BUDGET,decode=DEC,oracle_union=comp(np.where(VALID,ERR,np.inf).min(1),EVAL),reference_base_xlsr=comp(REF_BEST,EVAL),reference_base_seul=comp(BASE,EVAL),table=[])
CANDS=[]
for q in (0.1,0.2,0.3,0.4,0.45,0.5,0.55,0.6,0.7,0.8,1.0):
    r,e=run(q); OUT['table'].append(r); CANDS.append((r,e))
    print('TAB q',q,'cfg',r['config'],'part_reg',r['part_audio_reglage'],'cout',r['cout'],'reg',r['score_reglage']['composite'],'test',r['score_test']['composite'],'vs_base_xlsr',r['vs_base_xlsr']['delta'],r['vs_base_xlsr']['ic95'],flush=True)
ok=[x for x in CANDS if x[0]['cout']<=BUDGET]
r,e=min(ok,key=lambda x:x[0]['score_reglage']['composite'])
OUT['choix_sur_reglage']=r
json.dump(dict(margin_max=r['marge_max'],wF=r['config']['wF'],a=r['config']['a'],b=r['config']['b'],K=16,beam_fw=32,q=r['part_cible'],source=BNB+' + '+FNB),open(SELJ,'w'))
print('CHOIX',json.dumps(r,ensure_ascii=False),flush=True)
print('ORACLE',json.dumps(OUT['oracle_union']),flush=True)
json.dump(OUT,open(OUTJ,'w'),indent=1,ensure_ascii=False,default=str)
pickle.dump(dict(ids=ids,TUNE=TUNE,EVAL=EVAL,GEN=GEN,W=W,DU=DU,eprod=BASE,best_e=e,A_e=e,B_e=e),open(OUTJ[:-5]+'_sel.pkl','wb'))
print('FIN %.0fs'%(time.time()-t0),flush=True)
