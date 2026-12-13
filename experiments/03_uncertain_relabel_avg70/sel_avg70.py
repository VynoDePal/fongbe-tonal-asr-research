# Reevaluation de la verification KD INT8 sur le N-best d'avg70 (w2v-BERT 0.7 + w2vc12 0.3, KenLM A_5, faisceau 32 -> 16).
# A. seuil actuel (marge <= 0.457) et reglage actuel (a 0.5, b 0.5, lam 0.3) ; B. seuil actuel, reglage re-regle ;
# C. seuils par part d'audio fixee sur les 1000 clips de reglage, choix sur le reglage seul sous contrainte de RTF estime.
# Repere : meme calcul sur l'ancien N-best w2v-BERT (diag_wnb/nb_all.pkl).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,json,pickle,math,argparse,time
import numpy as np,torch,torch.nn.functional as F
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/official')
from score import tokens,_distance
ap=argparse.ArgumentParser()
ap.add_argument('--nb',default=S+'/diag_wnb/nb_all_avg70.pkl'); ap.add_argument('--nb-ref',default=S+'/diag_wnb/nb_all.pkl')
ap.add_argument('--tune-from',default=S+'/diag_wnb/nb_1000.pkl'); ap.add_argument('--lp',default=S+'/lm/val_logprobs_kd_int8.pkl')
ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=12); ap.add_argument('--boot',type=int,default=1000)
ap.add_argument('--seed',type=int,default=20261130); ap.add_argument('--rtf-base',type=float,default=0.741); ap.add_argument('--rtf-kd',type=float,default=0.4886)
ap.add_argument('--rtf-max',type=float,default=0.93); ap.add_argument('--old-margin',type=float,default=0.45702280932724904)
A=ap.parse_args(); t00=time.time()
def r5(v): return round(float(v),5)
D=pickle.load(open(A.lp,'rb')); VOC=D['vocab']; LP={x['id']:x['lp'] for x in D['items']}; DUR={x['id']:float(x['dur']) for x in D['items']}; del D
TID={x['id'] for x in pickle.load(open(A.tune_from,'rb'))['items']}
CUR=[]; SYM={}
def exact(lp64,texts):
    ids=[[SYM[c] for c in t if c in SYM] for t in texts]; n=len(ids); T,V=lp64.shape
    L=max(1,max(len(s) for s in ids)); tg=torch.zeros(n,L,dtype=torch.long)
    for j,s in enumerate(ids):
        if s: tg[j,:len(s)]=torch.tensor(s,dtype=torch.long)
    nll=F.ctc_loss(lp64[:,None,:].expand(T,n,V).contiguous(),tg,torch.full((n,),T,dtype=torch.long),torch.tensor([len(s) for s in ids],dtype=torch.long),blank=0,reduction='none',zero_infinity=False)
    v=(-nll).numpy(); return np.where(np.isfinite(v),v,-1e4)
def job(i):
    x=CUR[i]; texts=[h['text'] for h in x['hyps'] if h.get('rank32',-1)>=0]
    lp=LP.get(x['id'])
    if lp is None or not texts: return i,{}
    return i,dict(zip(texts,exact(torch.log_softmax(torch.from_numpy(lp.astype(np.float32)).double(),-1),texts)))
def build(path):
    global CUR,SYM
    NB=pickle.load(open(path,'rb')); assert NB['vocab']==VOC; SYM={s:i for i,s in enumerate(VOC)}; CUR=NB['items']
    with Pool(A.procs) as p: EX=dict(p.map(job,range(len(CUR)),chunksize=8))
    CL={}
    for i,x in enumerate(CUR):
        R=tokens(x['ref'],False)
        if not R: continue
        H=[h for h in x['hyps'] if h.get('rank32',-1)>=0]
        if not H or min(h['rank32'] for h in H)!=0: continue
        texts=[h['text'] for h in H]
        CL[x['id']]=dict(gen=x['group']=='general',w=math.sqrt(len(R)),dur=DUR[x['id']],err=[_distance(R,tokens(t,False))/len(R) for t in texts],
            r32=[h['rank32'] for h in H],comb=[h['comb32'] for h in H],ctc=[h['ctc'] for h in H],lm=[h['lmU'] for h in H],nw=[float(h['nw']) for h in H],kd=[EX[i].get(t,np.nan) for t in texts])
    CUR=[]; return CL
def mats(CL,ids):
    N=len(ids); K=max(len(CL[i]['err']) for i in ids)
    def pad(key,fill=np.nan,dt=float):
        M=np.full((N,K),fill,dtype=dt)
        for j,i in enumerate(ids): M[j,:len(CL[i][key])]=CL[i][key]
        return M
    M=dict(ERR=pad('err'),R32=pad('r32',-1,int),COMB=pad('comb'),CTC=pad('ctc'),LM=pad('lm'),NW=pad('nw',0.0),KD=pad('kd'))
    M['P']=M['R32']>=0; M['P0']=np.argmax(M['R32']==0,axis=1)
    return M
NEW=build(A.nb); REF=build(A.nb_ref)
ids=[i for i in NEW if i in REF]
print('clips avg70',len(NEW),'ref',len(REF),'communs',len(ids),'%.0fs'%(time.time()-t00),flush=True)
GEN=np.array([NEW[i]['gen'] for i in ids]); W=np.array([NEW[i]['w'] for i in ids]); DU=np.array([NEW[i]['dur'] for i in ids])
TUNE=np.array([i in TID for i in ids]); EVAL=~TUNE; N=len(ids); AR=np.arange(N)
def comp(e,sel):
    g=sel&GEN; r=sel&~GEN; a=(W[g]*e[g]).sum()/W[g].sum(); b=(W[r]*e[r]).sum()/W[r].sum()
    return dict(general=r5(a),religieux=r5(b),composite=r5(a+0.5*b))
def compv(EV,sel):
    g=sel&GEN; r=sel&~GEN
    return (EV[:,g]*W[g]).sum(1)/W[g].sum()+0.5*(EV[:,r]*W[r]).sum(1)/W[r].sum()
rng=np.random.default_rng(A.seed); IG=np.where(EVAL&GEN)[0]; IR=np.where(EVAL&~GEN)[0]
BG=IG[rng.integers(0,len(IG),(A.boot,len(IG)))]; BR=IR[rng.integers(0,len(IR),(A.boot,len(IR)))]
def bcomp(e): return (W[BG]*e[BG]).sum(1)/W[BG].sum(1)+0.5*(W[BR]*e[BR]).sum(1)/W[BR].sum(1)
def boot(e1,e0):
    d=bcomp(e1)-bcomp(e0); return dict(delta_moy=r5(d.mean()),ic95=[r5(np.percentile(d,2.5)),r5(np.percentile(d,97.5))],p_aucun_gain=round(float((d>=0).mean()),4))
AB=[(a,b) for a in (0.25,0.5,0.75,1.0) for b in (0.0,0.5,1.0,2.0)]; LAM=[0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0]
CFG=[dict(a=a,b=b,lam=l) for a,b in AB for l in LAM]+[dict(beam=1,lam=l) for l in LAM]
FIX=CFG.index(dict(a=0.5,b=0.5,lam=0.3))
def prep(M):
    def score(c): return (M['COMB'] if 'beam' in c else M['CTC']+c['a']*M['LM']+c['b']*M['NW'])+c['lam']*M['KD']
    def pick(Sc): return np.where(M['P'],np.nan_to_num(Sc,nan=-1e18),-np.inf).argmax(1)
    M['EVALL']=np.stack([M['ERR'][AR,pick(score(c))] for c in CFG]); M['EPROD']=M['ERR'][AR,M['P0']]
    C=np.where(M['P'],M['COMB'],-np.inf); s=-np.sort(-C,axis=1)
    M['MARGIN']=np.where(np.isfinite(s[:,1]),s[:,0]-s[:,1],1e9)
    return M
def run(M,gate,fixed):
    EG=np.where(gate[None,:],M['EVALL'],M['EPROD'][None,:]); b=FIX if fixed else int(np.argmin(compv(EG,TUNE))); e=EG[b]; ep=M['EPROD']
    ft=float(DU[gate&TUNE].sum()/DU[TUNE].sum()); fe=float(DU[gate&EVAL].sum()/DU[EVAL].sum())
    return dict(config=CFG[b],part_audio_reglage=round(ft,3),part_audio_test=round(fe,3),rtf_estime_reglage=round(A.rtf_base+A.rtf_kd*ft,3),
        score_reglage=comp(e,TUNE),score_test=comp(e,EVAL),delta_test=r5(comp(e,EVAL)['composite']-comp(ep,EVAL)['composite']),bootstrap_test=boot(e,ep),
        ameliores_pct=round(100*float((e<ep-1e-12)[EVAL].mean()),1),degrades_pct=round(100*float((e>ep+1e-12)[EVAL].mean()),1),_e=e)
def thr_q(M,q,U):
    it=np.where(TUNE)[0]; o=it[np.argsort(-U[it])]; cf=np.cumsum(DU[o])/DU[it].sum(); return U[o[min(int(np.searchsorted(cf,q)),len(o)-1)]]
OUT={}
for name,CL in (('avg70',NEW),('w2v_reference',REF)):
    M=prep(mats(CL,ids)); R={'production_decode_beams':dict(reglage=comp(M['EPROD'],TUNE),test=comp(M['EPROD'],EVAL))}
    old=M['MARGIN']<=A.old_margin
    R['A_seuil_actuel_reglage_actuel']=run(M,old,True)
    R['B_seuil_actuel_reglage_rerelge']=run(M,old,False)
    U=-M['MARGIN']; cands=[]
    for q in (0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.5,0.6,1.0):
        th=thr_q(M,q,U) if q<1 else -1e18; g=U>=th if q<1 else np.ones(N,bool)
        r=run(M,g,False); r['part_cible']=q; r['marge_max']=r5(-th) if q<1 else None; cands.append(r)
    R['C_seuils_parts_audio']=cands
    ok=[r for r in cands+[R['B_seuil_actuel_reglage_rerelge']] if r['rtf_estime_reglage']<=A.rtf_max]
    best=min(ok,key=lambda r:r['score_reglage']['composite'])
    R['choix_sur_reglage']={k:v for k,v in best.items() if k!='_e'}
    R['choix_sur_reglage']['marge_max']=best.get('marge_max',r5(A.old_margin))
    gq=np.random.default_rng(7).random(N)<best['part_audio_reglage']
    R['temoin_hasard_meme_part']={k:v for k,v in run(M,gq,False).items() if k!='_e'}
    OUT[name]=dict(R=R,best_e=best['_e'],eprod=M['EPROD'])
    for k in ('A_seuil_actuel_reglage_actuel','B_seuil_actuel_reglage_rerelge'):
        v=R[k]; print('TAB',name,k,v['config'],v['part_audio_test'],v['score_test'],v['delta_test'],v['bootstrap_test']['ic95'],flush=True)
    for v in cands: print('TAB',name,'q',v['part_cible'],v['marge_max'],v['config'],'rtf',v['rtf_estime_reglage'],'reg',v['score_reglage']['composite'],'test',v['score_test']['composite'],v['delta_test'],v['bootstrap_test']['ic95'],flush=True)
    print('CHOIX',name,json.dumps(R['choix_sur_reglage'],ensure_ascii=False),flush=True)
    print('HASARD',name,R['temoin_hasard_meme_part']['delta_test'],R['temoin_hasard_meme_part']['bootstrap_test']['ic95'],flush=True)
# Systeme complet avg70 + KD contre w2v + KD (meme simulation decode_beams, choix faits sur le reglage)
e1=OUT['avg70']['best_e']; e0=OUT['w2v_reference']['best_e']
cmp=dict(avg70_kd=comp(e1,EVAL),w2v_kd=comp(e0,EVAL),delta=r5(comp(e1,EVAL)['composite']-comp(e0,EVAL)['composite']),bootstrap=boot(e1,e0),
         avg70_seul_vs_w2v_seul=boot(OUT['avg70']['eprod'],OUT['w2v_reference']['eprod']))
print('SYSTEMES',json.dumps(cmp,ensure_ascii=False),flush=True)
def clean(R):
    o={}
    for k,v in R.items():
        if isinstance(v,dict): o[k]={a:b for a,b in v.items() if a!='_e'}
        elif isinstance(v,list): o[k]=[{a:b for a,b in x.items() if a!='_e'} for x in v]
        else: o[k]=v
    return o
json.dump(dict(clips=N,reglage=int(TUNE.sum()),test=int(EVAL.sum()),avg70=clean(OUT['avg70']['R']),w2v_reference=clean(OUT['w2v_reference']['R']),systemes=cmp,args=vars(A)),open(A.out,'w'),indent=1,ensure_ascii=False,default=str)
print('FIN_SEL %.0fs'%(time.time()-t00),flush=True)
