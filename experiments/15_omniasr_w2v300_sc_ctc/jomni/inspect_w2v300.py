# Compare les cles des checkpoints omniASR W2V 300M et CTC 300M v2 et verifie que CTCModel.load_meta charge W2V 300M. Lecture seule.
import sys,torch
S='/workspace/zindi'; sys.path.insert(0,S+'/scripts')
from ctc_model import CTCModel
def sd_of(p):
    c=torch.load(p,map_location='cpu',weights_only=False)
    print(p,'cles_haut',sorted(c.keys())[:10] if isinstance(c,dict) else type(c),flush=True)
    return c['model'] if isinstance(c,dict) and 'model' in c else c
W=sd_of(S+'/model/omniASR-W2V-300M.pt'); C=sd_of(S+'/model/omniASR-CTC-300M-v2.pt')
kw=set(W); kc=set(C)
print('W2V',len(kw),'CTC',len(kc),'communes',len(kw&kc))
print('seulement_W2V',sorted(kw-kc)[:40])
print('seulement_CTC',sorted(kc-kw)[:40])
bad=[k for k in kw&kc if tuple(W[k].shape)!=tuple(C[k].shape)]
print('formes_differentes',bad[:20])
print('dtype',next(iter(W.values())).dtype)
m=CTCModel(36); m.load_meta(W)
d=max(float((W['encoder.layers.%d.self_attn.q_proj.weight'%i].float()-C['encoder.layers.%d.self_attn.q_proj.weight'%i].float()).abs().mean()) for i in (0,12,23))
print('LOAD_META_OK ecart_moyen_q_proj_W2V_vs_CTC %.4g'%d)
