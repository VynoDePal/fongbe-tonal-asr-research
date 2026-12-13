# Controle INT8 (quantize_dynamic des nn.Linear) des decodeurs Mini-AED sur CPU, un thread par processus :
# scores FP32 CPU et INT8 des memes hypotheses a partir de la meme memoire encodeur float16.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, json, time, pickle, argparse, copy
import numpy as np, torch, torch.nn as nn
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from aed_lib import load_dec, seq_scores
ap=argparse.ArgumentParser()
ap.add_argument('--sc',required=True); ap.add_argument('--mem',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--procs',type=int,default=14); ap.add_argument('--ckpt',action='append',default=[])
A=ap.parse_args()
D=pickle.load(open(A.sc,'rb')); ORDER=D['order']; OFFS=D['offs']; CLIPS=D['clips']
G={}
def init():
    torch.set_num_threads(1)
    G['mem']=np.load(A.mem,mmap_mode='r'); G['m']={}
    for s in A.ckpt:
        k,p=s.split('=',1); m,_=load_dec(p)
        G['m'][k]=(m,torch.ao.quantization.quantize_dynamic(copy.deepcopy(m),{nn.Linear},dtype=torch.qint8))
def run(i):
    cid=ORDER[i]; seqs=CLIPS[cid]['seqs']
    H=torch.from_numpy(np.asarray(G['mem'][OFFS[i]:OFFS[i+1]],dtype=np.float32))[None]; out={}
    with torch.inference_mode():
        for k,(m,q) in G['m'].items():
            for tag,mod in (('c',m),('q',q)):
                kvs=mod.cross_kv(H) if mod.cross else None
                out[k[0]+tag+k[1:]]=seq_scores(mod,kvs,seqs)[0].double().numpy()
    return cid,out
if __name__=='__main__':
    t0=time.time()
    with Pool(A.procs,initializer=init) as p: res=dict(p.map(run,range(len(ORDER)),chunksize=4))
    pickle.dump({'clips':res,'duree_s':round(time.time()-t0)},open(A.out,'wb'))
    print('FIN_INT8',json.dumps({'clips':len(res),'duree_s':round(time.time()-t0),'cles':sorted(next(iter(res.values())))}),flush=True)
