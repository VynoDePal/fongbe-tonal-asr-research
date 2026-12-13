# Faisceau CTC + n-gramme de syllabes pour la tete syllabique. Le separateur de mots est fusionne dans le blank,
# chaque syllabe devient un jeton qui commence un mot (mode BPE de pyctcdecode).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, random, time, json, argparse, gc
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance
ap=argparse.ArgumentParser(); ap.add_argument('--pkl',required=True); ap.add_argument('--grid',required=True); ap.add_argument('--procs',type=int,default=10)
A=ap.parse_args()
O='/workspace/zindi/lm'
D=pickle.load(open(A.pkl,'rb')); voc=D['vocab']; items=D['items']
rg=random.Random(0)
gen=[x for x in items if x['group']=='general']; rel=[x for x in items if x['group']=='religieux']
def merge(lp):
    lp=lp.astype(np.float32); m=np.delete(lp,1,axis=1); m[:,0]=np.logaddexp(lp[:,0],lp[:,1]); return m.astype(np.float16)
SUB=[dict(group=x['group'],ref=x['ref'],dur=x['dur'],lp=merge(x['lp'])) for x in rg.sample(gen,700)+rg.sample(rel,300)]
del D,items,gen,rel; gc.collect()
SYL=voc[2:]
labels=['']+[chr(0x2581)+s for s in SYL]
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
        if i!=prev and i>0: s.append(SYL[i-1])
        prev=i
    return ' '.join(s)
def run(cfg):
    lm,alpha,beta,beam=cfg
    dec=get_dec(lm,alpha,beta); acc={}; t0=time.time()
    for x in SUB:
        lp=x['lp'].astype(np.float32)
        h=greedy(lp) if dec is None else ' '.join(dec.decode(lp,beam_width=beam).split())
        r=tokens(x['ref'],False); hh=tokens(h,True)
        if not r: continue
        E=_distance(r,hh); L=len(r); a=acc.setdefault(x['group'],[0.,0.])
        a[0]+=math.sqrt(L)*E/L; a[1]+=math.sqrt(L)
    res={g:round(a[0]/a[1],5) for g,a in acc.items()}
    return dict(lm=lm,alpha=alpha,beta=beta,beam=beam,general=res['general'],religieux=res['religieux'],dec_rtf=round((time.time()-t0)/sum(x['dur'] for x in SUB),4))
if __name__=='__main__':
    print('exemple glouton:',greedy(SUB[0]['lp'].astype(np.float32))[:100],flush=True)
    cfgs=[tuple(c) for c in json.load(open(A.grid))]
    with Pool(min(A.procs,len(cfgs))) as p:
        for r in p.imap_unordered(run,cfgs): print(json.dumps(r),flush=True)
    print('FIN')
