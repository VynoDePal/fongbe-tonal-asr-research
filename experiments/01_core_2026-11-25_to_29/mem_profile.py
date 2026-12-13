import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='1'
import sys, csv, json, time, resource
def rss():
    for l in open('/proc/self/status'):
        if l.startswith('VmRSS'): return int(l.split()[1])/1e6
def hwm():
    for l in open('/proc/self/status'):
        if l.startswith('VmHWM'): return int(l.split()[1])/1e6
print('debut rss %.3f'%rss(),flush=True)
import numpy as np, torch
torch.set_num_threads(1)
print('import torch rss %.3f hwm %.3f'%(rss(),hwm()),flush=True)
sys.path.insert(0,'/workspace/zindi/scripts')
from ctc_model import CTCModel
from torch.ao.nn.quantized.dynamic import Linear as QLinear
W=sys.argv[1]
voc=json.load(open(W+'/vocab.json'))
m=CTCModel(len(voc),drop=0.0,mask_prob=0.0,lin=lambda i,o: QLinear(i,o,dtype=torch.qint8))
print('construit rss %.3f hwm %.3f'%(rss(),hwm()),flush=True)
sd=torch.load(W+'/model_int8.pt',map_location='cpu',weights_only=False)
print('sd charge rss %.3f hwm %.3f'%(rss(),hwm()),flush=True)
m.load_state_dict(sd); del sd; m.eval()
import gc; gc.collect()
print('modele pret rss %.3f hwm %.3f'%(rss(),hwm()),flush=True)
sys.path.insert(0,'/workspace/zindi/scripts'); from infer import read_wav
rows=list(csv.DictReader(open('/workspace/zindi/val_check.csv',encoding='utf-8-sig')))
rows=sorted(rows,key=lambda r:0)[:200]
with torch.inference_mode():
    for j,r in enumerate(rows):
        x=read_wav('/workspace/zindi/data/'+r['audio_path']); w=torch.from_numpy(x); w=(w-w.mean())/(w.std()+1e-7)
        lg,fl=m(w[None],torch.tensor([len(w)]))
        if j<3 or j%40==0 or len(x)>14*16000: print('utt',j,'%.1fs'%(len(x)/16000),'rss %.3f hwm %.3f'%(rss(),hwm()),flush=True)
print('fin rss %.3f hwm %.3f'%(rss(),hwm()))

