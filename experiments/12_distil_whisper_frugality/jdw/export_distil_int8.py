# Export INT8 dynamique (nn.Linear) de distil-whisper/distil-large-v3.5 pour le test de frugalite (aucun affinage, source en lecture seule).
# L'embedding des tokens (non quantifiable par quantize_dynamic) est stocke en FP16 pour reduire la taille ; il est remis en FP32 au chargement.
import os,sys,shutil,gc
import torch,torch.nn as nn
from transformers import WhisperForConditionalGeneration
src,out=sys.argv[1],sys.argv[2]
assert not os.path.exists(out),'existe '+out
m=WhisperForConditionalGeneration.from_pretrained(src,dtype=torch.float32); m.eval()
n=sum(p.numel() for p in m.parameters())
print('parametres',n,'encodeur_couches',m.config.encoder_layers,'decodeur_couches',m.config.decoder_layers,'d_model',m.config.d_model,flush=True)
q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8,inplace=True)
sd=q.state_dict()
k='model.decoder.embed_tokens.weight'; sd[k]=sd[k].half()
os.makedirs(out)
torch.save(sd,os.path.join(out,'model_int8.pt'))
for f in os.listdir(src):
    if (f.endswith('.json') or f.endswith('.txt')) and 'safetensors' not in f:
        shutil.copy(os.path.join(src,f),os.path.join(out,f))
print('taille_int8',os.path.getsize(os.path.join(out,'model_int8.pt')),flush=True)
print('FIN_EXPORT',flush=True)
