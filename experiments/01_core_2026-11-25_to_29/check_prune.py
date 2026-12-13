import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys,pickle,random,math,json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'/workspace/zindi/official')
from score import tokens,_distance
pkl,lm,uni,al,be,tag=sys.argv[1:7]; al=float(al); be=float(be)
D=pickle.load(open(pkl,'rb')); voc=D['vocab']; it=D['items']; del D
rg=random.Random(0); gi=[x for x in it if x['group']=='general']; ri=[x for x in it if x['group']=='religieux']
IT=rg.sample(gi,700)+rg.sample(ri,300)
G={}
def init():
    from pyctcdecode import build_ctcdecoder
    u=open(uni,encoding='utf-8').read().split()
    G['d']=build_ctcdecoder(['']+voc[1:],kenlm_model_path=lm,unigrams=u,alpha=al,beta=be)
def run(i):
    x=IT[i]; rt=tokens(x['ref'],False)
    if not rt: return None
    lp=x['lp'].astype(np.float32); d=G['d']
    def lst(ph):
        out=[]
        for b in d.decode_beams(lp,beam_width=32,prune_history=ph):
            t=' '.join(b[0].split())
            if t not in out: out.append(t)
        return out
    e=lambda t:_distance(rt,tokens(t,False))/len(rt)
    a=lst(False); b=lst(True); top=' '.join(d.decode(lp,beam_width=32).split())
    return dict(g=x['group'],w=math.sqrt(len(rt)),dec=e(top),f1=e(a[0]),t1=e(b[0]),f16=min(e(t) for t in a[:16]),t16=min(e(t) for t in b[:16]),nf=len(a),nt=len(b),same=int(b[0]==top))
if __name__=='__main__':
    with Pool(14,initializer=init) as p: R=[r for r in p.map(run,range(len(IT)),chunksize=4) if r]
    def agg(k):
        o={}
        for g in ('general','religieux'):
            q=[r for r in R if r['g']==g]; o[g]=round(sum(r['w']*r[k] for r in q)/sum(r['w'] for r in q),5)
        o['composite']=round(o['general']+0.5*o['religieux'],5); return o
    res=dict(tag=tag,decode=agg('dec'),beams_sans_elagage_top1=agg('f1'),beams_avec_elagage_top1=agg('t1'),oracle16_sans_elagage=agg('f16'),oracle16_avec_elagage=agg('t16'),
        distinctes_sans_elagage=round(float(np.mean([r['nf'] for r in R])),2),distinctes_avec_elagage=round(float(np.mean([r['nt'] for r in R])),2),pct_top1_elague_egal_decode=round(100*float(np.mean([r['same'] for r in R])),1))
    print(json.dumps(res,ensure_ascii=False)); json.dump(res,open('/workspace/zindi/diag_omni/check_prune_'+tag+'.json','w'),ensure_ascii=False,indent=1)
