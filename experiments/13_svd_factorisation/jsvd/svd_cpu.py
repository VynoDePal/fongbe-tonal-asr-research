# Vitesse et taille du CTC 1B factorise par SVD (rangs de svd_dump.py), INT8 dynamique, un thread CPU, sans GPU.
# Les valeurs des poids n'influent pas sur le temps : les facteurs sont aux bonnes dimensions mais non charges (mesure de cout seulement).
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,csv,io,time,json,torch,torch.nn as nn,numpy as np,soundfile as sf
torch.set_num_threads(1)
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
ARCH={'dim':1280,'layers':48,'ffn':5120,'heads':16}
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))[:int(sys.argv[2])]
W=[]
for r in rows:
    w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    W.append(torch.from_numpy((w-w.mean())/(w.std()+1e-7)))
audio=sum(len(w) for w in W)/16000
for rho in [float(x) for x in sys.argv[1].split(',')]:
    torch.manual_seed(0); m=CTCModel(36,drop=0.0,mask_prob=0.0,**ARCH).eval()
    if rho<1:
        for l in m.layers:
            for n in ('q','k','v','o','fc1','fc2'):
                L=getattr(l,n); mo,ni=L.weight.shape; r=int(round(rho*mo*ni/(mo+ni)))
                setattr(l,n,nn.Sequential(nn.Linear(ni,r,bias=False),nn.Linear(r,mo)))
    q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8,inplace=True)
    b=io.BytesIO(); torch.save(q.state_dict(),b); size=b.tell()
    t=time.perf_counter()
    with torch.inference_mode():
        for w in W: q(w[None],torch.tensor([len(w)]))
    el=time.perf_counter()-t
    print('CPU',json.dumps(dict(rho=rho,taille_int8_Mo=round(size/1e6,1),audio_s=round(audio,1),temps_s=round(el,1),rtf_encodeur=round(el/audio,3))),flush=True)
    del q,m
print('FIN_CPU',flush=True)
