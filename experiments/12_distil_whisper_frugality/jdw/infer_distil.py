# Inference CPU de distil-large-v3.5 INT8 (export_distil_int8.py), un thread, sans reseau ni GPU, pour measure_frugality.py.
# Le modele n'a pas ete affine sur le fongbe : seules la taille, la vitesse et la memoire ont un sens, pas la qualite.
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import sys,csv,json,argparse,time,gc
import numpy as np,torch,torch.nn as nn,soundfile as sf
torch.set_num_threads(1)
ap=argparse.ArgumentParser()
ap.add_argument('--csv',required=True); ap.add_argument('--root',required=True); ap.add_argument('--output',required=True)
ap.add_argument('--weights',required=True); ap.add_argument('--beams',type=int,default=1); ap.add_argument('--max-new',type=int,default=128)
ap.add_argument('--stats',default='')
a=ap.parse_args()
t0=time.perf_counter()
from transformers import WhisperForConditionalGeneration,WhisperConfig,WhisperFeatureExtractor,WhisperTokenizer,GenerationConfig
from torch.ao.nn.quantized.dynamic import Linear as QL
cfg=WhisperConfig.from_pretrained(a.weights)
with torch.device('meta'):
    m=WhisperForConditionalGeneration(cfg)
def swap(mod):
    for n,c in mod.named_children():
        if type(c) is nn.Linear: setattr(mod,n,QL(c.in_features,c.out_features,bias_=c.bias is not None,dtype=torch.qint8))
        else: swap(c)
swap(m); m.to_empty(device='cpu')
sd=torch.load(os.path.join(a.weights,'model_int8.pt'),map_location='cpu',weights_only=False)
for k in list(sd):
    if torch.is_tensor(sd[k]) and sd[k].dtype==torch.float16: sd[k]=sd[k].float()
m.load_state_dict(sd,strict=True); del sd; gc.collect(); m.eval()
m.generation_config=GenerationConfig.from_pretrained(a.weights)
fe=WhisperFeatureExtractor.from_pretrained(a.weights); tok=WhisperTokenizer.from_pretrained(a.weights)
t_load=time.perf_counter()-t0
rows=list(csv.DictReader(open(a.csv,encoding='utf-8-sig')))
out=[]; enc_t=0.0; dec_t=0.0; ntok=0; audio=0.0
with torch.inference_mode():
    for r in rows:
        w,sr=sf.read(os.path.join(a.root,r['audio_path']),dtype='float32')
        if w.ndim>1: w=w.mean(1)
        assert sr==16000
        audio+=len(w)/16000
        x=fe(w,sampling_rate=16000,return_tensors='pt').input_features
        t1=time.perf_counter(); enc=m.model.encoder(x); t2=time.perf_counter()
        g=m.generate(encoder_outputs=enc,max_new_tokens=a.max_new,num_beams=a.beams,task='transcribe')
        t3=time.perf_counter(); enc_t+=t2-t1; dec_t+=t3-t2; ntok+=int(g.shape[1])
        out.append((r['id'],' '.join(tok.decode(g[0],skip_special_tokens=True).split())))
with open(a.output,'w',encoding='utf-8',newline='') as f:
    wr=csv.writer(f); wr.writerow(['id','transcription']); wr.writerows(out)
S=dict(clips=len(rows),audio_s=round(audio,1),chargement_s=round(t_load,1),encodeur_s=round(enc_t,1),decodeur_s=round(dec_t,1),
    tokens_moy=round(ntok/max(1,len(rows)),1),encodeur_s_par_clip=round(enc_t/max(1,len(rows)),2),decodeur_s_par_clip=round(dec_t/max(1,len(rows)),2))
print('STATS',json.dumps(S),file=sys.stderr,flush=True)
if a.stats: json.dump(S,open(a.stats,'w'))
