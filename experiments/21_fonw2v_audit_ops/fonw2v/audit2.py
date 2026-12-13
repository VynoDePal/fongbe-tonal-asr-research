# Audit FonW2V etape 2 : etat du quantificateur, signatures fairseq2, sanity GPU (lecture seule, aucun entrainement).
import inspect,torch
P='/workspace/fonw2v_audit/ckpt/omniASR-W2V-300M.pt'
ck=torch.load(P,map_location='cpu',weights_only=True,mmap=True)
print('model_key',ck.get('model_key'))
sd=ck['model']
nu=int(sd['quantizer.num_updates']); print('num_updates',nu)
mx,mn,dc=(2.0,0.1,0.999995); print('temperature_reprise',max(mx*dc**nu,mn))
for k in ('quantizer.entries','quantizer.entry_proj.weight','final_proj.weight','final_target_proj.weight','masker.temporal_mask_embed'):
    v=sd[k].float(); print('STAT',k,'moy %.4g std %.4g max %.4g'%(v.mean(),v.std(),v.abs().max()))
from fairseq2.models.wav2vec2.model import Wav2Vec2Model
print('SIG forward',inspect.signature(Wav2Vec2Model.forward))
print('SIG run_frontend',inspect.signature(Wav2Vec2Model.run_frontend))
import fairseq2.nn as fnn
BL=getattr(fnn,'BatchLayout',None)
print('BatchLayout',BL, inspect.signature(BL) if BL else None)
from fairseq2.models.wav2vec2 import vector_quantizer as vq
src=inspect.getsource(vq.GumbelWav2Vec2VectorQuantizer._compute_current_temp); print(src)
src=inspect.getsource(vq.GumbelWav2Vec2VectorQuantizer.forward); print(src[:1800])
print('cuda',torch.cuda.is_available(),torch.cuda.device_count(),[torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())])
print('arch_list',torch.cuda.get_arch_list())
a=torch.randn(4096,4096,device='cuda:0',dtype=torch.bfloat16); b=a@a; torch.cuda.synchronize(); print('bf16_matmul_ok',bool(torch.isfinite(b).all()))
print('flash_sdp',torch.backends.cuda.flash_sdp_enabled(),'mem_eff',torch.backends.cuda.mem_efficient_sdp_enabled())
