import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, random, time, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, _distance
O='/workspace/zindi/lm'
D=pickle.load(open(O+'/val_logprobs.pkl','rb')); voc=D['vocab']; items=D['items']
labels=['']+voc[1:]
rg=random.Random(0)
gen=[x for x in items if x['group']=='general']; rel=[x for x in items if x['group']=='religieux']
SUB=rg.sample(gen,700)+rg.sample(rel,300)
def run(c):
    from pyctcdecode import build_ctcdecoder
    uni=open(O+'/A.unigrams.txt',encoding='utf-8').read().split()
    dec=build_ctcdecoder(labels,kenlm_model_path=O+'/A_4.bin',unigrams=uni,alpha=c['alpha'],beta=c['beta'],unk_score_offset=c['unk'],lm_score_boundary=c['bound'])
    acc={}; t0=time.time()
    for x in SUB:
        lp=x['lp'].astype(np.float32)
        h=' '.join(dec.decode(lp,beam_width=32,beam_prune_logp=c['prune'],token_min_logp=c['tokmin']).split())
        r=tokens(x['ref']); hh=tokens(h)
        if not r: continue
        E=_distance(r,hh); L=len(r); a=acc.setdefault(x['group'],[0.,0.])
        a[0]+=math.sqrt(L)*E/L; a[1]+=math.sqrt(L)
    c=dict(c); c['general']=round(acc['general'][0]/acc['general'][1],5); c['religieux']=round(acc['religieux'][0]/acc['religieux'][1],5)
    c['dec_rtf']=round((time.time()-t0)/sum(x['dur'] for x in SUB),4)
    return c
if __name__=='__main__':
    G=[]
    for unk in (-10.0,-5.0,-3.0,-1.0):
        for bound in (True,False):
            for prune in (-10.0,-20.0):
                for tokmin in (-5.0,-8.0):
                    G.append(dict(alpha=0.8,beta=1.0,unk=unk,bound=bound,prune=prune,tokmin=tokmin))
    for unk in (-5.0,-3.0):
        for beta in (0.5,1.5,2.0):
            G.append(dict(alpha=0.8,beta=beta,unk=unk,bound=True,prune=-10.0,tokmin=-5.0))
    with Pool(14) as p:
        for r in p.imap_unordered(run,G): print(json.dumps(r),flush=True)
    print('FIN')
