# Re-classement des N meilleures hypotheses (CTC + KenLM mots) avec un n-gramme de syllabes tonales.
# score = combine + a*LMsyl + b*nsyl + c*logit ; poids choisis sur un pli, testes sur l'autre (5 decoupages).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, json, argparse, random, time, itertools
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance
from syllabify import syllabify
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',required=True); ap.add_argument('--lm',required=True); ap.add_argument('--uni',required=True)
ap.add_argument('--alpha',type=float,default=0.5); ap.add_argument('--beta',type=float,default=0.5); ap.add_argument('--beam',type=int,default=32)
ap.add_argument('--sylm',required=True); ap.add_argument('--K',type=int,default=32); ap.add_argument('--procs',type=int,default=14); ap.add_argument('--tag',required=True)
A=ap.parse_args()
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; ITEMS=D['items']; del D
labels=['']+voc[1:]
SYL=A.sylm.split(',')
G={}
def init():
    from pyctcdecode import build_ctcdecoder
    import kenlm
    uni=open(A.uni,encoding='utf-8').read().split()
    G['dec']=build_ctcdecoder(labels,kenlm_model_path=A.lm,unigrams=uni,alpha=A.alpha,beta=A.beta)
    G['syl']=[kenlm.Model(p) for p in SYL]
def run(i):
    x=ITEMS[i]; R=tokens(x['ref'],False)
    if not R: return None
    beams=G['dec'].decode_beams(x['lp'].astype(np.float32),beam_width=A.beam)[:A.K]
    F=[]; E=[]
    for b in beams:
        h=' '.join(b[0].split()); s=syllabify(h)
        F.append([float(b[-2]),float(b[-1])]+[m.score(s,bos=True,eos=True) for m in G['syl']]+[len(s.split())])
        E.append(_distance(R,tokens(h,False))/len(R))
    return dict(g=x['group'],w=math.sqrt(len(R)),F=F,E=E)
if __name__=='__main__':
    t0=time.time()
    with Pool(A.procs,initializer=init) as p: rows=[r for r in p.map(run,range(len(ITEMS)),chunksize=4) if r]
    N=len(rows); K=A.K; nf=len(rows[0]['F'][0])
    Fp=np.zeros((N,K,nf)); Ep=np.zeros((N,K)); M=np.zeros((N,K),bool)
    for i,r in enumerate(rows):
        n=len(r['E']); Fp[i,:n]=r['F']; Ep[i,:n]=r['E']; M[i,:n]=True
    W=np.array([r['w'] for r in rows]); GEN=np.array([r['g']=='general' for r in rows])
    def crit(err,idx):
        idx=np.asarray(idx); g=idx[GEN[idx]]; rl=idx[~GEN[idx]]
        sg=(W[g]*err[g]).sum()/W[g].sum(); sr=(W[rl]*err[rl]).sum()/W[rl].sum()
        return sg+0.5*sr, sg, sr
    def errs_for(cfg):
        k,li,a,b,c=cfg
        S=Fp[:,:k,1]+c*Fp[:,:k,0]+(a*Fp[:,:k,2+li] if li>=0 else 0)+b*Fp[:,:k,-1]
        S=np.where(M[:,:k],S,-np.inf)
        return Ep[np.arange(N),S.argmax(1)]
    AS=[0,0.05,0.1,0.2,0.3,0.5,0.7,1.0,1.5,2.0]; BS=[-1,-0.5,-0.25,0,0.25,0.5,1,2]; CS=[-0.3,0,0.3]
    grid=[(k,li,a,b,c) for k in (4,8,16,32) for li in range(len(SYL)) for a in AS for b in BS for c in CS]
    grid+= [(k,-1,0,b,c) for k in (4,8,16,32) for b in BS for c in CS]
    ALL=np.arange(N)
    EG=[errs_for(c) for c in grid]
    base=Ep[:,0]
    res={'tag':A.tag,'clips':N,'syl_lms':SYL,'K':K}
    res['top1']=[round(v,5) for v in crit(base,ALL)]
    res['oracle@32']=[round(v,5) for v in crit(np.where(M,Ep,9).min(1),ALL)]
    # meilleur reglage par modele de syllabes, en echantillon (optimiste)
    for li,name in [(-1,'aucun')]+list(enumerate(SYL)):
        cand=[j for j,c in enumerate(grid) if c[1]==li]
        j=min(cand,key=lambda j:crit(EG[j],ALL)[0])
        res['in_sample_best_'+os.path.basename(name)]={'cfg':grid[j],'crit':[round(v,5) for v in crit(EG[j],ALL)]}
    # validation croisee 2 plis x 5 decoupages stratifies
    cv=[]; cv_sel=[]; gains_clip=np.zeros(N); cnt=np.zeros(N)
    for seed in range(5):
        rg=random.Random(seed); f=np.zeros(N,int)
        for grp in (True,False):
            ids=[i for i in range(N) if GEN[i]==grp]; rg.shuffle(ids)
            for t,i in enumerate(ids): f[i]=t%2
        pred=np.zeros(N)
        for fold in (0,1):
            tr=np.where(f!=fold)[0]; te=np.where(f==fold)[0]
            j=min(range(len(grid)),key=lambda j:crit(EG[j],tr)[0])
            pred[te]=EG[j][te]; cv_sel.append(grid[j])
        cv.append(crit(pred,ALL)); gains_clip+=base-pred; cnt+=1
    cvm=np.array(cv)
    res['cv_moyenne']=[round(v,5) for v in cvm.mean(0)]; res['cv_ecart_type_crit']=round(float(cvm[:,0].std()),5)
    res['cv_reglages_choisis']=cv_sel
    # bootstrap apparie du gain (decoupage 0 refait)
    rg=np.random.default_rng(0); d=gains_clip/cnt; ws=W*np.where(GEN,1/W[GEN].sum(),0.5/W[~GEN].sum())
    bs=[]
    for _ in range(1000):
        ix=rg.integers(0,N,N); bs.append((ws[ix]*d[ix]).sum()/ (ws[ix].sum()/ws.sum()))
    bs=np.array(bs); res['gain_cv_bootstrap_IC95']=[round(float(np.percentile(bs,2.5)),5),round(float(np.percentile(bs,97.5)),5)]
    res['duree_s']=round(time.time()-t0)
    print(json.dumps(res,ensure_ascii=False,indent=1))
    json.dump(res,open('/workspace/zindi/logs/rerank_'+A.tag+'.json','w'),ensure_ascii=False,indent=1)
    pickle.dump({'rows':rows,'syl':SYL},open('/workspace/zindi/lm/rerank_feats_'+A.tag+'.pkl','wb'))
    print('FIN_RERANK')
