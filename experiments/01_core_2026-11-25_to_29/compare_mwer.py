# Comparaison KenLM de checkpoints w2v-BERT sur la validation complete :
# (1) parametres fixes (--fixed) sur les 3590 clips ;
# (2) parametres optimaux regles sur l echantillon de 1000 clips (meme tirage que tune_lm_pkl, graine 0) puis evalues sur les 2590 autres.
# Scores general / religieux, erreurs tonales, insertions / suppressions / substitutions, bootstrap apparie stratifie.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, json, argparse, random, time, collections
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance, measure, _base_tone
ap=argparse.ArgumentParser()
ap.add_argument('--sys',action='append',required=True); ap.add_argument('--fixed',default='A_5,0.5,0.5')
ap.add_argument('--lms',default='A_4,A_5'); ap.add_argument('--alphas',default='0.3,0.5,0.6,0.8'); ap.add_argument('--betas',default='0.5,1,2')
ap.add_argument('--pairs',action='append',default=[]); ap.add_argument('--boot',type=int,default=2000); ap.add_argument('--procs',type=int,default=14)
ap.add_argument('--out',required=True); ap.add_argument('--decide',action='store_true')
A=ap.parse_args()
O='/workspace/zindi/lm'
fx=A.fixed.split(','); FIXED=(fx[0],float(fx[1]),float(fx[2]))
GRID=[(l,float(al),float(be)) for l in A.lms.split(',') for al in A.alphas.split(',') for be in A.betas.split(',')]
CFG=list(dict.fromkeys([FIXED]+GRID)); IF=0
G={}
def build(lm,al,be):
    from pyctcdecode import build_ctcdecoder
    uni=open(O+'/'+lm.split('_')[0]+'.unigrams.txt',encoding='utf-8').read().split()
    return build_ctcdecoder(['']+G['voc'][1:],kenlm_model_path=O+'/'+lm+'.bin',unigrams=uni,alpha=al,beta=be)
def get_dec(lm,al,be):
    d=G['dec'].get(lm)
    if d is None: d=build(lm,al,be); G['dec'][lm]=d; G['cur'][lm]=(al,be)
    elif G['cur'][lm]!=(al,be):
        try: d.reset_params(alpha=al,beta=be)
        except Exception: d=build(lm,al,be); G['dec'][lm]=d
        G['cur'][lm]=(al,be)
    return d
def dec1(d,i): return ' '.join(d.decode(G['items'][i]['lp'].astype(np.float32),beam_width=32).split())
def run(task):
    c,i=task; lm,al,be=CFG[c]
    return c,i,dec1(get_dec(lm,al,be),i)
def load(path):
    D=pickle.load(open(path,'rb')); G['voc']=D['vocab']; G['items']=D['items']; G['dec']={}; G['cur']={}
def greedy(lp,voc):
    s=[];prev=-1
    for i in lp.argmax(-1).tolist():
        if i!=prev and i!=0: s.append(voc[i])
        prev=i
    return ' '.join(''.join(s).split())
def ops(r,h):
    n,m=len(r),len(h); D=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): D[i][0]=i
    for j in range(m+1): D[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1): D[i][j]=min(D[i-1][j]+1,D[i][j-1]+1,D[i-1][j-1]+(r[i-1]!=h[j-1]))
    i,j=n,m; ins=dl=sb=ts=0
    while i>0 or j>0:
        if i>0 and j>0 and D[i][j]==D[i-1][j-1]+(r[i-1]!=h[j-1]):
            if r[i-1]!=h[j-1]:
                sb+=1; ts+=int(_base_tone(r[i-1])[0]==_base_tone(h[j-1])[0])
            i-=1; j-=1
        elif i>0 and D[i][j]==D[i-1][j]+1: dl+=1; i-=1
        else: ins+=1; j-=1
    return ins,dl,sb,ts
REF=None
def err(i,h): return _distance(RT[i],tokens(h,False))/len(RT[i])
def scores(e,idx):
    out={}
    for g in ('general','religieux'):
        q=[i for i in idx if GR[i]==g]
        out[g]=round(sum(W[i]*e[i] for i in q)/sum(W[i] for i in q),5)
    out['critere']=round(out['general']+0.5*out['religieux'],5); return out
def detail(hyp,idx):
    d=scores({i:err(i,hyp[i]) for i in idx},idx)
    for g in ('general','religieux'):
        q=[i for i in idx if GR[i]==g]
        m=measure([(REF[i],hyp[i]) for i in q])
        o=np.array([ops(RT[i],tokens(hyp[i],False)) for i in q]).sum(0); n=sum(len(RT[i]) for i in q)
        d[g+'_detail']=dict(TSER=round(m['TSER'],5),TER_conditionnel=round(m['TER_conditional'],5),SER_sans_tons=round(m['segmental_SER_without_tones'],5),insertions=round(float(o[0])/n,5),suppressions=round(float(o[1])/n,5),substitutions=round(float(o[2])/n,5),substitutions_ton_seul=round(float(o[3])/n,5))
    return d
R={}; ERR={}
for spec in A.sys:
    name,path=spec.split('=',1); t0=time.time(); load(path); items=G['items']
    if REF is None:
        REF=[x['ref'] for x in items]; RT=[tokens(r,False) for r in REF]; GR=[x['group'] for x in items]; W=[math.sqrt(len(t)) for t in RT]; IDS=[x['id'] for x in items]
        rg=random.Random(0); gi=[k for k,x in enumerate(items) if x['group']=='general']; ri=[k for k,x in enumerate(items) if x['group']=='religieux']
        SUB=rg.sample(gi,700)+rg.sample(ri,300)
        TUNE=[i for i in SUB if RT[i]]; TS=set(TUNE); ALL=[i for i in range(len(items)) if RT[i]]; HELD=[i for i in ALL if i not in TS]
        print('clips',len(ALL),'reglage',len(TUNE),'test',len(HELD),'configurations',len(CFG),flush=True)
        d1=get_dec('A_5',0.5,0.5); dec1(d1,ALL[0]); d1=get_dec('A_5',0.8,1.0); fresh=build('A_5',0.8,1.0)
        same=sum(int(dec1(d1,i)==dec1(fresh,i)) for i in ALL[:30])
        print('controle reset_params : decodages identiques a un decodeur neuf',same,'/ 30',flush=True)
        G['dec']={}; G['cur']={}
    else: assert [x['id'] for x in items]==IDS, name
    tasks=[(c,i) for c in range(len(CFG)) for i in TUNE]+[(IF,i) for i in ALL if i not in TS]
    with Pool(A.procs) as p: out=p.map(run,tasks,chunksize=16)
    H=collections.defaultdict(dict)
    for c,i,h in out: H[c][i]=h
    E={c:{i:err(i,H[c][i]) for i in TUNE} for c in range(len(CFG))}
    best=min(range(len(CFG)),key=lambda c:scores(E[c],TUNE)['critere'])
    if best!=IF:
        with Pool(A.procs) as p:
            for c,i,h in p.map(run,[(best,i) for i in HELD],chunksize=16): H[best][i]=h
    gh={i:greedy(items[i]['lp'].astype(np.float32),G['voc']) for i in ALL}
    R[name]=dict(fichier=path,glouton=scores({i:err(i,gh[i]) for i in ALL},ALL),fixe=dict(cfg=list(FIXED),**detail(H[IF],ALL)),regle=dict(cfg=list(CFG[best]),scores_reglage=scores(E[best],TUNE),**detail(H[best],HELD)),duree_s=round(time.time()-t0))
    ERR[name]=dict(glouton={i:err(i,gh[i]) for i in ALL},fixe={i:err(i,H[IF][i]) for i in ALL},regle={i:err(i,H[best][i]) for i in HELD})
    r=R[name]; print(name,'| glouton',r['glouton']['critere'],'| fixe',r['fixe']['general'],r['fixe']['religieux'],r['fixe']['critere'],'| regle',r['regle']['cfg'],'reglage',r['regle']['scores_reglage']['critere'],'test',r['regle']['general'],r['regle']['religieux'],r['regle']['critere'],'|',r['duree_s'],'s',flush=True)
def boot(a,b,key,idx,seed=0):
    rng=np.random.default_rng(seed); bs=np.zeros(A.boot); obs=0.0
    for g,wt in (('general',1.0),('religieux',0.5)):
        q=[i for i in idx if GR[i]==g]; w=np.array([W[i] for i in q]); d=np.array([ERR[a][key][i]-ERR[b][key][i] for i in q])
        obs+=wt*(w*d).sum()/w.sum(); ix=rng.integers(0,len(q),(A.boot,len(q))); bs+=wt*(w[ix]*d[ix]).sum(1)/w[ix].sum(1)
    lo,hi=np.percentile(bs,[2.5,97.5]); p=min(1.0,2*min(float((bs>=0).mean()),float((bs<=0).mean())))
    return dict(diff=round(float(obs),5),ic95=[round(float(lo),5),round(float(hi),5)],p=round(p,4))
pairs=list(A.pairs); dec=None
if A.decide:
    mw=[n for n in R if n.startswith('mwer_')]; cc=[n for n in R if n.startswith('ctcc_')]
    for n in mw:
        s=n.split('_',1)[1]; pairs.append(n+':base')
        if 'ctcc_'+s in R: pairs.append(n+':ctcc_'+s)
    for n in cc: pairs.append(n+':base')
    bm=min(mw,key=lambda n:R[n]['regle']['scores_reglage']['critere']); bc=min(cc,key=lambda n:R[n]['regle']['scores_reglage']['critere'])
    pairs+=[bm+':'+bc]
PR={}
for pr in dict.fromkeys(pairs):
    a_,b_=pr.split(':'); PR[pr]=dict(glouton=boot(a_,b_,'glouton',ALL),fixe=boot(a_,b_,'fixe',ALL),regle_test=boot(a_,b_,'regle',HELD))
    print('PAIRE',pr,json.dumps(PR[pr]),flush=True)
if A.decide:
    ok=[PR[k]['regle_test']['ic95'][1]<0 and PR[k]['fixe']['diff']<0 for k in (bm+':base',bm+':'+bc)]
    dec=dict(robust=bool(all(ok)),best_mwer=bm,best_mwer_step=int(bm.split('_')[1]),best_mwer_cfg=R[bm]['regle']['cfg'],best_ctcc=bc,regle='meilleur pas choisi sur les 1000 clips de reglage ; gain robuste si IC95 du gain sur les 2590 clips de test < 0 contre le depart ET contre le meilleur controle, et gain a parametres fixes sur les 3590 clips')
    print('DECISION',json.dumps(dec),flush=True)
json.dump(dict(systemes=R,paires=PR,decision=dec),open(A.out,'w'),ensure_ascii=False,indent=1)
print('FIN_COMPARE')
