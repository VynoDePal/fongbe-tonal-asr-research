# Reclassement du N-best W2V-BERT + KenLM par la probabilite CTC exacte de modeles acoustiques independants (B1U, KD, CTC 1B)
# et, en repere, par Whisper medium. Reglage sur les 1 000 clips habituels, test sur les autres clips de validation.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, json, pickle, math, argparse, time, itertools
import numpy as np, torch, torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens, _distance
ap=argparse.ArgumentParser()
ap.add_argument('--nb',default=S+'/diag_wnb/nb_all.pkl'); ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl'); ap.add_argument('--ws',default=S+'/diag_wnb/ws_all.pkl')
ap.add_argument('--models',default='b1u='+S+'/lm/val_logprobs.pkl,kd='+S+'/lm/val_logprobs_kd.pkl,c1b='+S+'/lm/val_logprobs_c1b.pkl')
ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=14); ap.add_argument('--boot',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261129); ap.add_argument('--limit',type=int,default=0)
A=ap.parse_args(); t00=time.time()
def r5(v): return None if v is None else round(float(v),5)
def r1(v): return None if v is None else round(float(v),1)
NB=pickle.load(open(A.nb,'rb')); voc=NB['vocab']; ITEMS=NB['items']
if A.limit: ITEMS=ITEMS[:A.limit]
SYM={s:i for i,s in enumerate(voc)}
MODELS=[s.split('=',1) for s in A.models.split(',')]
LPS={}
for m,f in MODELS:
    D=pickle.load(open(f,'rb')); assert D['vocab']==voc, m; LPS[m]={x['id']:x['lp'] for x in D['items']}
def exact(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def job(i):
    x=ITEMS[i]; texts=[h['text'] for h in x['hyps']]; out={}
    for m in LPS:
        lp=LPS[m].get(x['id'])
        out[m]=exact(torch.log_softmax(torch.from_numpy(lp.astype(np.float32)).double(),-1),texts) if lp is not None else np.full(len(texts),np.nan)
    return i,out
t0=time.time()
with Pool(A.procs) as p: EX=dict(p.map(job,range(len(ITEMS)),chunksize=8))
print('scores CTC exacts',len(EX),'%.0fs'%(time.time()-t0),flush=True)
WS=pickle.load(open(A.ws,'rb'))['scores'] if A.ws and os.path.exists(A.ws) else {}
TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}
CL=[]
for i,x in enumerate(ITEMS):
    R=tokens(x['ref'],False)
    if not R: continue
    H=x['hyps']; texts=[h['text'] for h in H]
    c=dict(id=x['id'],gen=x['group']=='general',w=math.sqrt(len(R)),err=[_distance(R,tokens(t,False))/len(R) for t in texts])
    for k,d,src in (('r32',-1,'rank32'),('r64',-1,'rank64'),('wh',-1,'wh_rank'),('whg',False,'wh_greedy'),('comb32',np.nan,'comb32'),('comb64',np.nan,'comb64'),('ctc',np.nan,'ctc'),('lm',np.nan,'lmU'),('nw',0,'nw')):
        c[k]=[h.get(src,d) for h in H]
    for m in LPS: c[m]=list(EX[i][m])
    ws=WS.get(x['id'],{}); c['W']=[float(np.sum(ws[t][1])) if t in ws else np.nan for t in texts]
    c['p0']=c['r32'].index(0); CL.append(c)
N=len(CL); K=max(len(c['err']) for c in CL); AR=np.arange(N)
def pad(key,fill=np.nan,dt=float):
    M=np.full((N,K),fill,dtype=dt)
    for i,c in enumerate(CL): M[i,:len(c[key])]=c[key]
    return M
ERR=pad('err'); R32=pad('r32',-1,int); R64=pad('r64',-1,int); WHR=pad('wh',-1,int); WHG=pad('whg',False,bool)
FE={k:pad(k) for k in ['comb32','comb64','ctc','lm','nw','W']+list(LPS)}
P=R32>=0; E=R64>=0; U=P|(WHR>=0)|WHG
GEN=np.array([c['gen'] for c in CL]); Wt=np.array([c['w'] for c in CL]); P0=np.array([c['p0'] for c in CL])
TUNE=np.array([c['id'] in TID for c in CL]); EVAL=~TUNE
print('clips',N,'reglage',int(TUNE.sum()),'test',int(EVAL.sum()),flush=True)
def comp(e,sel):
    o={}
    for g,gm in (('general',GEN),('religieux',~GEN)):
        m=sel&gm; o[g]=r5((Wt[m]*e[m]).sum()/Wt[m].sum()) if m.any() else None
    o['composite']=r5((o['general'] or 0)+0.5*(o['religieux'] or 0)); return o
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN
    return (EV[:,g]*Wt[g]).sum(1)/Wt[g].sum()+0.5*(EV[:,r]*Wt[r]).sum(1)/Wt[r].sum()
def pick(Sc,M): return np.where(M,np.nan_to_num(Sc,nan=-1e18),-np.inf).argmax(1)
def omin(M): return np.where(M,ERR,np.inf).min(1)
rng=np.random.default_rng(A.seed); IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(A.boot,len(IG)))]; BR=IR[rng.integers(0,len(IR),(A.boot,len(IR)))]
def bcomp(e): return (Wt[BG]*e[BG]).sum(1)/Wt[BG].sum(1)+0.5*(Wt[BR]*e[BR]).sum(1)/Wt[BR].sum(1)
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0); return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]; LAM=[0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0]; LAM2=[0.1,0.2,0.3,0.5,0.75,1.0]
def build(c):
    Sc=FE[c['beam']].copy() if 'beam' in c else c.get('wc',1.0)*FE['ctc']+c['a']*FE['lm']+c['b']*FE['nw']
    for f,l in c['feat']: Sc=Sc+l*FE[f]
    return Sc
def fit(cfgs,M):
    best=None
    for s in range(0,len(cfgs),400):
        ch=cfgs[s:s+400]; IX=np.stack([pick(build(c),M) for c in ch]); EV=ERR[AR[None,:],IX]; v=compv(EV,TUNE); b=int(np.argmin(v))
        if best is None or v[b]<best[0]: best=(v[b],EV[b],IX[b],ch[b])
    return best[1],best[2],best[3]
def fam(feats,cb):
    o=[]
    for combo in itertools.product(*[LAM if len(feats)==1 else LAM2 for _ in feats]):
        ft=list(zip(feats,combo))
        o+=[{'a':a,'b':b,'feat':ft} for a,b in AB]
        if len(feats)==1: o+=[{'a':a,'b':b,'wc':0.5,'feat':ft} for a,b in AB]
        if cb: o.append({'beam':cb,'feat':ft})
    return o
def ctrl(cb): return [{'a':a,'b':b,'feat':[]} for a,b in AB]+([{'beam':cb,'feat':[]}] if cb else [])
MS=list(LPS); e_prod=ERR[AR,P0]; r0=comp(e_prod,EVAL)['composite']; RES={}; TAB=[]
FAMS=[('controle_ctc_kenlm_reregle',[])]+[('plus_'+m,[m]) for m in MS]+[('plus_'+'+'.join(c),list(c)) for c in itertools.combinations(MS,2)]+[('plus_W_whisper',['W'])]
if 'b1u' in MS: FAMS.append(('plus_b1u+W',['b1u','W']))
for X,(M,cb) in {'P_production_16hyp':(P,'comb32'),'E_faisceau64_32hyp':(E,'comb64')}.items():
    oc=comp(omin(M),EVAL)['composite']; R={'_reference':dict(production=comp(e_prod,EVAL),oracle=comp(omin(M),EVAL),ecart_oracle=r5(r0-oc))}; ectl=None
    for nm,feats in FAMS:
        t1=time.time(); oe,oi,cf=fit(ctrl(cb) if not feats else fam(feats,cb),M)
        if not feats: ectl=oe
        rc=comp(oe,EVAL); bp=boot(oe,e_prod); bc=boot(oe,ectl) if feats else None
        R[nm]=dict(score=rc,delta_vs_production=r5(rc['composite']-r0),bootstrap_vs_production=bp,bootstrap_vs_controle=bc,config=cf,choix_different_pct=r1(100*(oi!=P0)[EVAL].mean()),
            clips_ameliores_pct=r1(100*(oe<e_prod-1e-12)[EVAL].mean()),clips_degrades_pct=r1(100*(oe>e_prod+1e-12)[EVAL].mean()),part_ecart_oracle_pct=r1(100*(r0-rc['composite'])/(r0-oc)) if r0>oc else None)
        TAB.append([X,nm,rc['general'],rc['religieux'],rc['composite'],r5(rc['composite']-r0),bp['ic95'][0],bp['ic95'][1],bc['delta_moy'] if bc else '',bc['ic95'][0] if bc else '',bc['ic95'][1] if bc else '',R[nm]['part_ecart_oracle_pct']])
        print('TAB',TAB[-1],'cfg',json.dumps(cf),'%.0fs'%(time.time()-t1),flush=True)
    RES[X]=R
OUT=dict(clips=N,clips_reglage=int(TUNE.sum()),clips_test=int(EVAL.sum()),modeles=dict(MODELS),reclassement=RES,duree_s=round(time.time()-t00))
json.dump(OUT,open(A.out,'w'),ensure_ascii=False,indent=1,default=str)
with open(A.out.replace('.json','.csv'),'w') as f:
    f.write('ensemble;methode;general;religieux;composite;delta_vs_production;ic95_bas;ic95_haut;delta_vs_controle;ic95c_bas;ic95c_haut;part_ecart_oracle_pct'+chr(10))
    for r in TAB: f.write(';'.join(str(v) for v in r)+chr(10))
print('FIN_ENS duree',OUT['duree_s'],flush=True)
