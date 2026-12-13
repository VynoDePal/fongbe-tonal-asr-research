# Audit FonW2V : inspection sure du checkpoint omniASR-W2V-300M (CPU, weights_only, mmap), comparaison stricte avec large_lv60k de fairseq2.
import sys,os,hashlib,collections
import torch
P='/workspace/fonw2v_audit/ckpt/omniASR-W2V-300M.pt'
print('taille_octets',os.path.getsize(P))
h=hashlib.sha256()
with open(P,'rb') as f:
    for b in iter(lambda:f.read(1<<24),b''): h.update(b)
print('sha256',h.hexdigest())
ck=torch.load(P,map_location='cpu',weights_only=True,mmap=True)
print('type',type(ck).__name__)
if isinstance(ck,dict):
    for k,v in ck.items():
        print('TOP',k,type(v).__name__, len(v) if hasattr(v,'__len__') else '')
        if not isinstance(v,dict) or k in ('model',): continue
        print('   ',{kk:(type(vv).__name__ if not isinstance(vv,(int,float,str,bool)) else vv) for kk,vv in list(v.items())[:30]})
sd=ck.get('model',ck) if isinstance(ck,dict) else ck
if isinstance(sd,dict) and 'model' in sd and isinstance(sd['model'],dict): sd=sd['model']
T={k:v for k,v in sd.items() if torch.is_tensor(v)}
print('tenseurs',len(T),'parametres',sum(v.numel() for v in T.values()))
print('dtypes',collections.Counter(str(v.dtype) for v in T.values()))
gr=collections.Counter(k.split('.')[0] if not k.startswith('encoder.layers') else 'encoder.layers' for k in T)
print('groupes',dict(gr))
for k,v in T.items():
    if 'layers.' in k and not ('layers.0.' in k): continue
    print('CLE',k,tuple(v.shape),str(v.dtype))
for k,v in T.items():
    if v.is_floating_point():
        if not torch.isfinite(v.float()).all(): print('NONFINI',k)
from fairseq2.models.wav2vec2 import Wav2Vec2Config
from fairseq2.models.wav2vec2.factory import create_wav2vec2_model
from fairseq2.models.transformer import TransformerNormOrder
c=Wav2Vec2Config(); e=c.encoder_config
e.model_dim=1024; e.num_encoder_layers=24; e.num_encoder_attn_heads=16; e.ffn_inner_dim=4096; e.dropout_p=0.0; e.layer_drop_p=0.2
c.quantized_dim=768; c.final_dim=768
e.layer_norm_features=False; e.feature_extractor_bias=True; e.feature_extractor_layer_norm_convs=True; e.layer_drop_p=0.0; e.norm_order=TransformerNormOrder.PRE; c.codebook_sampling_temperature=(2.0,0.1,0.999995)
print('CONFIG_REPLIQUE',c)
with torch.device('meta'): m=create_wav2vec2_model(c)
M={k:v for k,v in m.state_dict().items()}
print('modele_fs2 tenseurs',len(M),'parametres',sum(p.numel() for p in m.parameters()))
miss=[k for k in M if k not in T]; extra=[k for k in T if k not in M]
bad=[(k,tuple(T[k].shape),tuple(M[k].shape)) for k in M if k in T and tuple(T[k].shape)!=tuple(M[k].shape)]
print('MANQUANTES',len(miss),miss[:40]); print('EN_TROP',len(extra),extra[:40]); print('FORMES_DIFF',bad[:20])
print('MODULES',[n for n,_ in m.named_children()])
for n in ('quantizer','final_proj','final_target_proj','masker'):
    if hasattr(m,n): print('REPR',n,getattr(m,n))
