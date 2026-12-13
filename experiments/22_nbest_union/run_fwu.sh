#!/bin/bash
cd /workspace/zindi || exit 1
export PYTHONUNBUFFERED=1
O=diag_fwu
[ -e $O/done ] && { echo DEJA_FAIT; exit 1; }
for f in diag_avgsc/sel_avgsc3h.pkl diag_avgsc/nb_avgsc3h.pkl diag_fwft3/nb_fwft4.pkl lm/val_logprobs_avgsc3h.pkl lm/val_logprobs_fwft4.pkl diag_wnb/nb_1000.pkl scripts/cmp_align.py; do [ -s $f ] || { echo ABSENT $f; exit 1; }; done
mkdir -p $O
F=$(df --output=avail -BG /workspace | tail -1 | tr -dc 0-9); echo DISQUE_LIBRE_G $F
[ -s $O/inputs_sha256.txt ] || sha256sum diag_avgsc/sel_avgsc3h.pkl diag_avgsc/nb_avgsc3h.pkl diag_fwft3/nb_fwft4.pkl lm/val_logprobs_avgsc3h.pkl lm/val_logprobs_fwft4.pkl > $O/inputs_sha256.txt
cat > $O/union_sel.py <<'PYEOF'
# Test hors ligne : choix sur l'union des N-best a3h + fwft4 (KenLM AJ_5, faisceau 32 -> 16 chacun).
# Score(h) = CTC_a3h(h) + wF x CTC_fwft4(h) + a x KenLM(h) + b x nb_mots(h), CTC exact des deux modeles.
# fwft4 n'intervient que sur les tranches ou la marge du faisceau a3h est faible (part d'audio fixee sur le reglage, RTF estime <= 0.93).
# Reglage sur les 1000 clips de reglage, bootstrap apparie sur les 2590 clips de test face a a3h + XLS-R (diag_avgsc/sel_avgsc3h.pkl).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,json,time
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
t0=time.time(); O='diag_fwu'; KMAX=16; RTF_BASE=0.741; RTF_KD=0.65; RTF_MAX=0.93
def r5(v): return round(float(v),5)
K=pickle.load(open('diag_avgsc/sel_avgsc3h.pkl','rb'))
ids=list(K['ids']); TUNE=np.asarray(K['TUNE']); EVAL=np.asarray(K['EVAL']); GEN=np.asarray(K['GEN']); W=np.asarray(K['W']); DU=np.asarray(K['DU'])
REF_BEST=np.asarray(K['best_e']); REF_A=np.asarray(K['A_e']); A3=np.asarray(K['eprod'])
def ldnb(f):
    D=pickle.load(open(f,'rb')); return D['vocab'],{x['id']:x for x in D['items']}
def ldlp(f):
    D=pickle.load(open(f,'rb')); return D['vocab'],{x['id']:x['lp'] for x in D['items']}
VA,NA=ldnb('diag_avgsc/nb_avgsc3h.pkl'); VF,NF=ldnb('diag_fwft3/nb_fwft4.pkl')
VLA,LA=ldlp('lm/val_logprobs_avgsc3h.pkl'); VLF,LF=ldlp('lm/val_logprobs_fwft4.pkl')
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
    HA=top(a); HF=top(f)
    texts=[];info={};src=[]
    for h in HA:
        if h['text'] not in info: texts.append(h['text']); info[h['text']]=h; src.append(1)
    for h in HF:
        t=h['text']
        if t not in info: texts.append(t); info[t]=h; src.append(2)
        else: src[texts.index(t)]|=2
    dlm=max([abs(info[h['text']]['lmU']-h['lmU']) for h in HF if h['text'] in info] or [0.0])
    ca=exact(LA[i],texts); cf=exact(LF[i],texts)
    err=[_distance(R,tokens(t,False))/max(1,len(R)) for t in texts]
    comb=[h['comb32'] for h in HA]
    marg=(comb[0]-comb[1]) if len(comb)>1 else 1e9
    return j,dict(err=err,ca=ca,cf=cf,lm=[info[t]['lmU'] for t in texts],nw=[float(len(t.split())) for t in texts],src=src,marg=marg,dlm=dlm,nA=len(HA),nF=len(HF))
with Pool(12) as p: RES=dict(p.map(job,range(len(ids)),chunksize=8))
N=len(ids); Kx=max(len(RES[j]['err']) for j in range(N)); AR=np.arange(N)
def pad(k,fill=np.nan):
    M=np.full((N,Kx),fill)
    for j in range(N): v=RES[j][k]; M[j,:len(v)]=v
    return M
ERR=pad('err'); CA=pad('ca'); CF=pad('cf'); LM=pad('lm'); NW=pad('nw',0.0); SRC=pad('src',0).astype(int)
MARG=np.array([RES[j]['marg'] for j in range(N)])
print('CLIPS',N,'hyp_union_moy %.2f'%np.mean([len(RES[j]['err']) for j in range(N)]),'nA_moy %.2f nF_moy %.2f'%(np.mean([RES[j]['nA'] for j in range(N)]),np.mean([RES[j]['nF'] for j in range(N)])),
      'ecart_lm_max %.4f'%max(RES[j]['dlm'] for j in range(N)),'%.0fs'%(time.time()-t0),flush=True)
EP=ERR[:,0]
print('CONTROLE top1 a3h == eprod reference : ecart max %.2e'%np.abs(EP-A3).max(),flush=True)
assert np.abs(EP-A3).max()<1e-9,'top1 a3h different de la reference'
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
VALID={'union':~np.isnan(ERR),'a3h_seul':(SRC&1)>0}
WF=[0.0,0.25,0.5,0.75,1.0,1.5]; AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]
CFG=[dict(mode=m,wF=w,a=a,b=b) for m in VALID for w in WF for a,b in AB]
EVALL=[]
for c in CFG:
    Sc=CA+c['wF']*CF+c['a']*LM+c['b']*NW
    Sc=np.where(VALID[c['mode']],np.nan_to_num(Sc,nan=-1e18),-np.inf)
    EVALL.append(ERR[AR,Sc.argmax(1)])
EVALL=np.stack(EVALL)
U=-MARG
def thr_q(q):
    it=np.where(TUNE)[0]; o=it[np.argsort(-U[it])]; cf=np.cumsum(DU[o])/DU[it].sum(); return U[o[min(int(np.searchsorted(cf,q)),len(o)-1)]]
def run(gate,subset):
    idx=[k for k,c in enumerate(CFG) if subset(c)]
    EG=np.where(gate[None,:],EVALL[idx],EP[None,:]); b=idx[int(np.argmin(compv(EG,TUNE)))]; e=np.where(gate,EVALL[b],EP)
    ft=float(DU[gate&TUNE].sum()/DU[TUNE].sum()); fe=float(DU[gate&EVAL].sum()/DU[EVAL].sum())
    return dict(config=CFG[b],part_audio_reglage=round(ft,3),part_audio_test=round(fe,3),rtf_estime=round(RTF_BASE+RTF_KD*ft,3),
                score_reglage=comp(e,TUNE),score_test=comp(e,EVAL)),e
FAM={'union_2modeles':lambda c:c['mode']=='union' and c['wF']>0,'union_ctc_a3h_seul':lambda c:c['mode']=='union' and c['wF']==0,'fwft4_verificateur_nbest_a3h':lambda c:c['mode']=='a3h_seul' and c['wF']>0}
OUT=dict(clips=N,reglage=int(TUNE.sum()),test=int(EVAL.sum()),rtf=dict(base=RTF_BASE,fwft4=RTF_KD,max=RTF_MAX),
         reference=dict(a3h_seul=comp(A3,EVAL),a3h_xlsr_choix=comp(REF_BEST,EVAL),a3h_xlsr_A=comp(REF_A,EVAL)),familles={})
oracle={}
for nm,V in VALID.items():
    oracle[nm]=comp(np.where(V,ERR,np.inf).min(1),EVAL)
OUT['oracle_test']=oracle
BEST={}
for fam,sub in FAM.items():
    cands=[]
    for q in (0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0):
        g=U>=thr_q(q) if q<1 else np.ones(N,bool)
        r,e=run(g,sub); r['part_cible']=q; r['marge_max']=r5(-thr_q(q)) if q<1 else None
        r['vs_a3h_xlsr']=boot(e,REF_BEST); r['vs_a3h_seul']=boot(e,A3); cands.append((r,e))
        print('TAB',fam,'q',q,'cfg',r['config'],'rtf',r['rtf_estime'],'reg',r['score_reglage']['composite'],'test',r['score_test']['composite'],'vs_xlsr',r['vs_a3h_xlsr']['delta'],r['vs_a3h_xlsr']['ic95'],flush=True)
    ok=[x for x in cands if x[0]['rtf_estime']<=RTF_MAX]
    b=min(ok,key=lambda x:x[0]['score_reglage']['composite'])
    OUT['familles'][fam]=dict(choix_sur_reglage=b[0],toutes=[x[0] for x in cands]); BEST[fam]=b[1]
    print('CHOIX',fam,json.dumps(b[0],ensure_ascii=False),flush=True)
print('ORACLE_TEST',json.dumps(oracle),'REFERENCES',json.dumps(OUT['reference']),flush=True)
json.dump(OUT,open(O+'/union.json','w'),indent=1,ensure_ascii=False,default=str)
e=BEST['union_2modeles']
pickle.dump(dict(ids=ids,TUNE=TUNE,EVAL=EVAL,GEN=GEN,W=W,DU=DU,eprod=A3,best_e=e,A_e=e,B_e=e),open(O+'/sel_union.pkl','wb'))
print('FIN %.0fs'%(time.time()-t0),flush=True)
PYEOF
echo DEBUT $(date -u +%H:%M:%S)
taskset -c 0-13 python -I $O/union_sel.py > logs/fwu.log 2>&1 || { echo UNION_KO; grep -vi warn logs/fwu.log | tail -n 25 | cut -c1-500; exit 1; }
grep -E '^(CLIPS|CONTROLE|CHOIX|ORACLE|FIN)' logs/fwu.log | cut -c1-2500
grep -E '^TAB union_2modeles' logs/fwu.log | cut -c1-400
python -I scripts/cmp_align.py diag_avgsc/sel_avgsc3h.pkl $O/sel_union.pkl $O/cmp_union-vs-a3h_xlsr.json > logs/fwu_cmp.log 2>&1 && python3 -I -c "import json;d=json.load(open('$O/cmp_union-vs-a3h_xlsr.json'));print('CMP_ALIGN best_e',json.dumps(d['best_e']['nouveau_vs_ancien']))"
sha256sum -c $O/inputs_sha256.txt
sha256sum -c diag_omni/preserve_sha256.txt | grep -v ': OK'; echo SHA_APRES_VERIFIE
df -h /workspace | tail -n 1
touch $O/done; echo FIN_TOUT $(date -u +%H:%M:%S)

