# Decode toute la validation avec un systeme (char ou syl) et enregistre hypothese + indices de confiance.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, json, argparse, gc
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from syllabify import syllabify
ap=argparse.ArgumentParser()
ap.add_argument('--kind',required=True); ap.add_argument('--pkl',required=True); ap.add_argument('--lm',required=True); ap.add_argument('--uni',required=True)
ap.add_argument('--alpha',type=float,required=True); ap.add_argument('--beta',type=float,required=True); ap.add_argument('--beam',type=int,default=32)
ap.add_argument('--out',required=True); ap.add_argument('--procs',type=int,default=14)
A=ap.parse_args()
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; ITEMS=D['items']; del D
if A.kind=='syl':
    for x in ITEMS:
        lp=x['lp'].astype(np.float32); m=np.delete(lp,1,axis=1); m[:,0]=np.logaddexp(lp[:,0],lp[:,1]); x['lp']=m.astype(np.float16)
    labels=['']+[chr(0x2581)+s for s in voc[2:]]
else:
    labels=['']+voc[1:]
gc.collect()
_dec=[None]
def dec():
    if _dec[0] is None:
        from pyctcdecode import build_ctcdecoder
        uni=open(A.uni,encoding='utf-8').read().split()
        _dec[0]=build_ctcdecoder(labels,kenlm_model_path=A.lm,unigrams=uni,alpha=A.alpha,beta=A.beta)
    return _dec[0]
def run(i):
    x=ITEMS[i]; lp=x['lp'].astype(np.float32); T=max(1,lp.shape[0])
    beams=dec().decode_beams(lp,beam_width=A.beam,prune_history=True)
    t=' '.join(beams[0][0].split())
    hyp=syllabify(t) if A.kind=='char' else t
    mx=lp.max(1)
    c0=float(beams[0][4]); c1=float(beams[1][4]) if len(beams)>1 else c0-10.0
    return dict(id=x['id'],group=x['group'],ref=x['ref'],dur=x['dur'],hyp=hyp,T=T,
        conf=float(np.exp(mx).mean()),logconf=float(mx.mean()),minconf=float(np.sort(mx)[:max(1,T//20)].mean()),
        logit=float(beams[0][3])/T,comb=c0/T,margin=(c0-c1)/T,nsyl=len(hyp.split()))
if __name__=='__main__':
    with Pool(A.procs) as p: R=p.map(run,range(len(ITEMS)),chunksize=16)
    with open(A.out,'w',encoding='utf-8') as f:
        for r in R: f.write(json.dumps(r,ensure_ascii=False)+chr(10))
    print('FIN',A.kind,len(R),flush=True)
