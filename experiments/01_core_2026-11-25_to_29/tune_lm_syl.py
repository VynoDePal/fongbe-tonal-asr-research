# Reglage du decodage en faisceau pour la tete syllabique (labels = syllabe + marqueur, ' ' = separateur de mots).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, random, time, json, argparse
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance
ap=argparse.ArgumentParser(); ap.add_argument('--pkl',required=True); ap.add_argument('--grid',required=True); ap.add_argument('--full',action='store_true'); ap.add_argument('--procs',type=int,default=14)
A=ap.parse_args()
O='/workspace/zindi/lm'; M='\u00b7'
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; items=D['items']
labels=['',' ']+[s+M for s in voc[2:]]
rg=random.Random(0)
gen=[x for x in items if x['group']=='general']; rel=[x for x in items if x['group']=='religieux']
SUB=items if A.full else rg.sample(gen,700)+rg.sample(rel,300)
_dec={}
def get_dec(lm,alpha,beta):
    key=(lm,alpha,beta)
    if key not in _dec:
        if lm=='none': _dec[key]=None
        else:
            from pyctcdecode import build_ctcdecoder
            corpus=lm.split('_')[0]
            uni=open(O+'/'+corpus+'.unigrams.txt',encoding='utf-8').read().split()
            _dec[key]=build_ctcdecoder(labels,kenlm_model_path=O+'/'+lm+'.bin',unigrams=uni,alpha=alpha,beta=beta)
    return _dec[key]
def greedy(lp):
    s=[];prev=-1
    for i in lp.argmax(-1).tolist():
        if i!=prev and i>1: s.append(voc[i])
        prev=i
    return ' '.join(s)
def run(cfg):
    lm,alpha,beta,beam=cfg
    dec=get_dec(lm,alpha,beta); acc={}; t0=time.time()
    for x in SUB:
        lp=x['lp'].astype(np.float32)
        h=greedy(lp) if dec is None else ' '.join(dec.decode(lp,beam_width=beam).replace(M,' ').split())
        r=tokens(x['ref'],False); hh=tokens(h,True)
        if not r: continue
        E=_distance(r,hh); L=len(r); a=acc.setdefault(x['group'],[0.,0.])
        a[0]+=math.sqrt(L)*E/L; a[1]+=math.sqrt(L)
    res={g:round(a[0]/a[1],5) for g,a in acc.items()}
    return dict(lm=lm,alpha=alpha,beta=beta,beam=beam,general=res['general'],religieux=res['religieux'],dec_rtf=round((time.time()-t0)/sum(x['dur'] for x in SUB),4))
if __name__=='__main__':
    cfgs=[tuple(c) for c in json.load(open(A.grid))]
    with Pool(min(A.procs,len(cfgs))) as p:
        for r in p.imap_unordered(run,cfgs): print(json.dumps(r),flush=True)
    print('FIN')

