# Probabilites de validation du systeme INT8 (CPU, 1 thread par processus) sur l echantillon de 1000 clips de tune_lm_pkl.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys, csv, pickle, random, time
import numpy as np
from multiprocessing import Pool
S='/workspace/zindi'; W=S+'/system_w2v'
G={}
def init():
    import torch; torch.set_num_threads(1)
    sys.path.insert(0,S+'/scripts')
    import infer_w2v as I
    from transformers import SeamlessM4TFeatureExtractor
    G['I']=I; G['m']=I.load_model(W); G['fe']=SeamlessM4TFeatureExtractor.from_pretrained(W)
def run(job):
    import torch
    k,path=job; I=G['I']; w=I.read_wav(path); t0=time.time()
    with torch.inference_mode(): lp=I.logprobs(G['m'],G['fe'],w).numpy().astype(np.float16)
    return k,lp,time.time()-t0,len(w)/16000
if __name__=='__main__':
    D=pickle.load(open(S+'/lm/val_logprobs_w2v.pkl','rb')); items=D['items']; voc=D['vocab']; del D
    rg=random.Random(0)
    gen=[x for x in items if x['group']=='general']; rel=[x for x in items if x['group']=='religieux']
    SUB=rg.sample(gen,700)+rg.sample(rel,300)
    paths={}
    for f in ('Train_reliable','Train_religious'):
        for r in csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')): paths[r['id']]=S+'/data/'+r['audio_path']
    jobs=[(i,paths[SUB[i]['id']]) for i in sorted(range(len(SUB)),key=lambda i:-SUB[i]['dur'])]
    out=[None]*len(SUB); t0=time.time(); cpu=0.0; aud=0.0
    with Pool(int(sys.argv[2]),initializer=init) as p:
        for n,(k,lp,dt,du) in enumerate(p.imap_unordered(run,jobs,chunksize=2)):
            x=dict(SUB[k]); x['lp']=lp; out[k]=x; cpu+=dt; aud+=du
            if n%100==0: print('fait',n,len(jobs),'%.0fs'%(time.time()-t0),flush=True)
    mism=sum(1 for a,b in zip(SUB,out) if a['lp'].shape!=b['lp'].shape)
    pickle.dump({'vocab':voc,'items':out},open(sys.argv[1],'wb'))
    print('FIN',len(out),'trames differentes',mism,'audio %.0fs'%aud,'RTF moyen par processus %.3f'%(cpu/aud),'%.0fs'%(time.time()-t0))
