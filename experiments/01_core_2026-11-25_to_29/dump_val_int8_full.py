# Probabilites de validation completes (3590 clips) d un systeme w2v-BERT INT8 (CPU, 1 thread par processus).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys, csv, pickle, time, json
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; WD=sys.argv[1]
G={}
def init():
    import torch; torch.set_num_threads(1)
    sys.path.insert(0,S+'/scripts')
    import infer_w2v as I
    from transformers import SeamlessM4TFeatureExtractor
    G['I']=I; G['m']=I.load_model(WD); G['fe']=SeamlessM4TFeatureExtractor.from_pretrained(WD)
def run(job):
    import torch
    k,path=job; I=G['I']; w=I.read_wav(path); t0=time.time()
    with torch.inference_mode(): lp=I.logprobs(G['m'],G['fe'],w).numpy().astype(np.float16)
    return k,lp,time.time()-t0,len(w)/16000
if __name__=='__main__':
    rows=lambda f: list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
    items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
    voc=json.load(open(WD+'/vocab.json',encoding='utf-8'))
    jobs=[(k,S+'/data/'+r['audio_path']) for k,(g,r) in sorted(enumerate(items),key=lambda t:-float(t[1][1]['duration']))]
    out=[None]*len(items); t0=time.time()
    with Pool(int(sys.argv[3]),initializer=init) as p:
        for n,(k,lp,dt,du) in enumerate(p.imap_unordered(run,jobs,chunksize=2)):
            g,r=items[k]; out[k]=dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp)
            if n%500==0: print('fait',n,len(jobs),'%.0fs'%(time.time()-t0),flush=True)
    pickle.dump({'vocab':voc,'items':out},open(sys.argv[2],'wb')); print('FIN',len(out),'%.0fs'%(time.time()-t0))
