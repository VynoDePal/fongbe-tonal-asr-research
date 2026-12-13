# Verifie load_lowmem : pic RSS du chargement et egalite des log-probabilites avec load().
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, csv, resource, time
import numpy as np, torch, soundfile as sf
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
import xlsr_int8 as X
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
print('base_maxrss_Mo', round(rss()))
t=time.time(); m=X.load_lowmem(S+'/system_xlsr_sel'); print('lowmem_maxrss_Mo', round(rss()), 'charge_s', round(time.time()-t,1), flush=True)
rows=[r for r in csv.DictReader(open(S+'/data/Train_religious.csv',encoding='utf-8-sig')) if r['book']=='JDG'][:3]
W=[sf.read(S+'/data/'+r['audio_path'],dtype='float32')[0] for r in rows]
A=[X.logprobs(m,w) for w in W]; print('apres_infer_maxrss_Mo', round(rss()), flush=True)
del m
m2=X.load(S+'/system_xlsr_sel')
B=[X.logprobs(m2,w) for w in W]
print('ecart_max', max(float((a-b).abs().max()) for a,b in zip(A,B)), 'argmax_identique', all(bool((a.argmax(-1)==b.argmax(-1)).all()) for a,b in zip(A,B)))
