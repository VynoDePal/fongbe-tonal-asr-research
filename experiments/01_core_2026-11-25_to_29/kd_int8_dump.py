# Log-probabilites CTC du 300M distille (KD) en INT8 dynamique sur CPU, un thread par processus, et RTF mesure par clip.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys, csv, json, time, pickle, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, soundfile as sf
from multiprocessing import Pool
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
ap=argparse.ArgumentParser(); ap.add_argument('--weights',required=True); ap.add_argument('--out',required=True)
ap.add_argument('--procs',type=int,default=14); ap.add_argument('--limit',type=int,default=0)
a=ap.parse_args()
voc=json.load(open(os.path.join(a.weights,'vocab.json'),encoding='utf-8'))
def rows(f): return list(csv.DictReader(open(f'{S}/data/{f}.csv',encoding='utf-8-sig')))
items=[('general',r) for r in rows('Train_reliable') if r['recommended_validation']=='1']+[('religieux',r) for r in rows('Train_religious') if r['book']=='JDG']
if a.limit: items=items[:a.limit]
G={}
def init():
    torch.set_num_threads(1)
    t=time.perf_counter()
    m=CTCModel(len(voc),drop=0.0,mask_prob=0.0); m.eval()
    q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8)
    q.load_state_dict(torch.load(os.path.join(a.weights,'model_int8.pt'),map_location='cpu',weights_only=False)); q.eval()
    G['m']=q; G['load']=time.perf_counter()-t
def job(j):
    g,r=items[j]; w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    t=time.perf_counter()
    with torch.inference_mode():
        x=torch.from_numpy(w); x=(x-x.mean())/(x.std()+1e-7)
        lg,fl=G['m'](x[None],torch.tensor([len(x)]))
        lp=F.log_softmax(lg[0,:int(fl[0])].float(),-1).numpy().astype(np.float16)
    el=time.perf_counter()-t
    return j,dict(id=r['id'],group=g,ref=r['transcription'] or '',dur=float(r['duration']),lp=lp),el,len(w)/16000,G['load']
t0=time.time(); out=[None]*len(items); tt=0.0; au=0.0; ld=[]
with Pool(a.procs,initializer=init) as p:
    for k,(j,it,el,d,l) in enumerate(p.imap_unordered(job,range(len(items)),chunksize=4)):
        out[j]=it; tt+=el; au+=d; ld.append(l)
        if k%500==0: print('fait',k,len(items),'%.0fs'%(time.time()-t0),flush=True)
pickle.dump({'vocab':voc,'items':out},open(a.out,'wb'))
print('FIN_KDINT8',json.dumps(dict(clips=len(out),audio_s=round(au,1),rtf_modele_1thread=round(tt/au,4),chargement_s=round(float(np.mean(ld)),1),duree_s=round(time.time()-t0))),flush=True)
