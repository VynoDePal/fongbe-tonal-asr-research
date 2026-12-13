# Vitesse et taille de XLS-R factorise (rangs de svd_xlsr_dump.py), INT8 dynamique, un thread CPU, sans GPU.
# Mesure de cout seulement (facteurs aux bonnes dimensions, poids non charges). Ecrit {rho: rtf} dans le JSON de sortie.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,csv,io,time,json,torch,torch.nn as nn,numpy as np,soundfile as sf
torch.set_num_threads(1)
from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
S='/workspace/zindi'
cfg=Wav2Vec2Config.from_dict(torch.load(S+'/runs/xlsr_ext/best.pt',map_location='cpu',weights_only=False)['config'])
rows=list(csv.DictReader(open(S+'/val_check.csv',encoding='utf-8-sig')))[:int(sys.argv[2])]
X=[]
for r in rows:
    w,sr=sf.read(S+'/data/'+r['audio_path'],dtype='float32')
    if w.ndim>1: w=w.mean(1)
    X.append(torch.from_numpy(np.ascontiguousarray((w-w.mean())/np.sqrt(w.var()+1e-7),dtype=np.float32))[None])
audio=sum(x.shape[1] for x in X)/16000
PATHS=[('attention','q_proj'),('attention','k_proj'),('attention','v_proj'),('attention','out_proj'),('feed_forward','intermediate_dense'),('feed_forward','output_dense')]
RES={}
for rho in [float(x) for x in sys.argv[1].split(',')]:
    torch.manual_seed(0); m=Wav2Vec2ForCTC(cfg).eval()
    if rho<1:
        for l in m.wav2vec2.encoder.layers:
            for p,c in PATHS:
                par=getattr(l,p); L=getattr(par,c); mo,ni=L.weight.shape; r=int(round(rho*mo*ni/(mo+ni)))
                setattr(par,c,nn.Sequential(nn.Linear(ni,r,bias=False),nn.Linear(r,mo)))
    q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8,inplace=True)
    b=io.BytesIO(); torch.save(q.state_dict(),b); size=b.tell()
    with torch.inference_mode():
        q(input_values=X[0]); t=time.perf_counter()
        for x in X: q(input_values=x)
    el=time.perf_counter()-t; RES[str(rho)]=el/audio
    print('CPU',json.dumps(dict(rho=rho,taille_int8_Mo=round(size/1e6,1),audio_s=round(audio,1),temps_s=round(el,1),rtf=round(el/audio,4))),flush=True)
    del q,m
json.dump(RES,open(sys.argv[3],'w'))
print('FIN_CPU',flush=True)
