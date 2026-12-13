# Oracle N-best : erreur de la 1re hypothese vs meilleure parmi les k premieres (formule Zindi), diversite, et re-selection MBR sans reference.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, json, argparse, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance
ap=argparse.ArgumentParser()
ap.add_argument('--pkl',required=True); ap.add_argument('--lm',default='none'); ap.add_argument('--uni',default='')
ap.add_argument('--alpha',type=float,default=0.5); ap.add_argument('--beta',type=float,default=0.5); ap.add_argument('--beam',type=int,default=32)
ap.add_argument('--procs',type=int,default=14); ap.add_argument('--tag',required=True)
A=ap.parse_args()
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; ITEMS=D['items']; del D
labels=['']+voc[1:]
_dec=[None]
def dec():
    if _dec[0] is None:
        from pyctcdecode import build_ctcdecoder
        if A.lm=='none': _dec[0]=build_ctcdecoder(labels)
        else:
            uni=open(A.uni,encoding='utf-8').read().split()
            _dec[0]=build_ctcdecoder(labels,kenlm_model_path=A.lm,unigrams=uni,alpha=A.alpha,beta=A.beta)
    return _dec[0]
TS=(1.0,3.0,10.0)
def run(i):
    x=ITEMS[i]; R=tokens(x['ref'],False)
    if not R: return None
    lp=x['lp'].astype(np.float32)
    beams=dec().decode_beams(lp,beam_width=A.beam)
    toks=[tokens(' '.join(b[0].split()),False) for b in beams]
    sc=[float(b[-1]) for b in beams]
    errs=[_distance(R,t)/len(R) for t in toks]
    K=min(16,len(toks)); mbr={}
    if K>1:
        M=np.zeros((K,K))
        for a in range(K):
            for b in range(a+1,K):
                d=_distance(toks[a],toks[b]); M[a,b]=d; M[b,a]=d
        for T in TS:
            s=np.array(sc[:K])/T; p=np.exp(s-s.max()); p/=p.sum()
            mbr[T]=errs[int((M@p).argmin())]
    else:
        for T in TS: mbr[T]=errs[0]
    return dict(g=x['group'],w=math.sqrt(len(R)),errs=errs,nb=len(beams),nd=len(set(' '.join(t) for t in toks)),mbr=mbr)
if __name__=='__main__':
    t0=time.time()
    with Pool(A.procs) as p: rows=[r for r in p.map(run,range(len(ITEMS)),chunksize=4) if r]
    def agg(f):
        out={}
        for g in ('general','religieux'):
            q=[r for r in rows if r['g']==g]
            if q: out[g]=round(sum(r['w']*f(r) for r in q)/sum(r['w'] for r in q),5)
        out['critere']=round(out.get('general',0)+0.5*out.get('religieux',0),5)
        return out
    res={'tag':A.tag,'clips':len(rows),'lm':A.lm,'alpha':A.alpha,'beta':A.beta,'beam':A.beam}
    for k in (1,2,4,8,16,32): res['oracle@%d'%k]=agg(lambda r,k=k: min(r['errs'][:k]))
    for T in TS: res['mbr16_T%g'%T]=agg(lambda r,T=T: r['mbr'][T])
    res['hyp_distinctes_moy']=round(sum(r['nd'] for r in rows)/len(rows),2)
    res['clips_1_seule_hyp_pct']=round(100*sum(1 for r in rows if r['nd']<=1)/len(rows),1)
    res['clips_oracle_meilleur_pct']=round(100*sum(1 for r in rows if min(r['errs'])<r['errs'][0])/len(rows),1)
    res['clips_top1_parfait_pct']=round(100*sum(1 for r in rows if r['errs'][0]==0)/len(rows),1)
    res['duree_s']=round(time.time()-t0)
    print(json.dumps(res,ensure_ascii=False,indent=1))
    json.dump(res,open('/workspace/zindi/logs/oracle_'+A.tag+'.json','w'),ensure_ascii=False,indent=1)
    print('FIN_ORACLE')
