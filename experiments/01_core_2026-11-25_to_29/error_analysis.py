import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, pickle, math, json, collections, re
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens, measure
from rapidfuzz.distance import Levenshtein
O='/workspace/zindi/lm'
D=pickle.load(open(O+'/val_logprobs.pkl','rb')); voc=D['vocab']; items=D['items']
labels=['']+voc[1:]
_dec=None
def dec():
    global _dec
    if _dec is None:
        from pyctcdecode import build_ctcdecoder
        uni=open(O+'/A.unigrams.txt',encoding='utf-8').read().split()
        _dec=build_ctcdecoder(labels,kenlm_model_path=O+'/A_4.bin',unigrams=uni,alpha=0.8,beta=1.0)
    return _dec
def greedy(lp):
    s=[];prev=-1
    for i in lp.argmax(-1).tolist():
        if i!=prev and i!=0: s.append(voc[i])
        prev=i
    return ' '.join(''.join(s).split())
def run(x):
    lp=x['lp'].astype(np.float32)
    return x['group'], x['ref'], greedy(lp), ' '.join(dec().decode(lp,beam_width=32).split()), x['dur']
base=lambda t: re.sub(r'[0-9]','',t)
def ops(pairs):
    c=collections.Counter()
    for r,h in pairs:
        R=tokens(r); H=tokens(h); c["ref"]+=len(R)
        for op in Levenshtein.editops(R,H):
            if op.tag=="replace":
                c["sub_ton_seul" if base(R[op.src_pos])==base(H[op.dest_pos]) else "sub_base"]+=1
            elif op.tag=="delete": c["suppression"]+=1
            else: c["insertion"]+=1
    return {k:(v if k=="ref" else round(100*v/c["ref"],2)) for k,v in c.items()}
if __name__=='__main__':
    with Pool(14) as p: R=p.map(run,items,chunksize=20)
    out={}
    for g in ('general','religieux'):
        G=[x for x in R if x[0]==g and tokens(x[1])]
        for name,k in (('glouton',2),('faisceau_lm',3)):
            pairs=[(x[1],x[k]) for x in G]
            m=measure(pairs)
            out[g+'/'+name]={'n':len(pairs),'measure':{kk:(round(v,5) if isinstance(v,float) else v) for kk,v in (m.items() if isinstance(m,dict) else [('val',m)]) if not isinstance(v,(dict,list))},'ops_pct_ref':ops(pairs)}
        # erreur selon la duree
        b=collections.defaultdict(list)
        for x in G:
            rr=tokens(x[1]); e=Levenshtein.distance(rr,tokens(x[3]))/len(rr)
            b['<4s' if x[4]<4 else '4-8s' if x[4]<8 else '8-12s' if x[4]<12 else '>=12s'].append(e)
        out[g+'/faisceau_lm_par_duree']={k:(len(v),round(sum(v)/len(v),4)) for k,v in sorted(b.items())}
    json.dump(out,open('/workspace/zindi/logs/error_analysis.json','w'),indent=1,ensure_ascii=False)
    print(json.dumps(out,indent=1,ensure_ascii=False)); print("FIN")
