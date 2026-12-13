# Chargement et inference CPU de FonW2V affine (OmniSC, fw_train_ft.py) quantifie INT8 dynamique (nn.Linear).
# Meme interface que /workspace/zindi/scripts/xlsr_int8.py : export, load, load_lowmem, logprobs. Audio brut si no_norm.
# Usage CLI : python -I fw_int8.py export ckpt dossier_sortie
import os, sys, json, gc
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE=os.path.dirname(os.path.abspath(__file__))
for _p in ('/workspace/zindi/scripts',HERE):
    if _p not in sys.path: sys.path.insert(0,_p)
from omni_sc import OmniSC
def _build(cfg):
    return OmniSC(cfg['n_vocab'],cfg['n_syl'],taps=cfg['taps'],syl_taps=cfg['syl_taps'],char_head=cfg['char_head'],cond=cfg['cond'],drop=0.0,mask_prob=0.0)
def export(ckpt, out):
    ck=torch.load(ckpt,map_location='cpu',weights_only=False); o=ck['omni_sc']; voc=ck['vocab']
    cfg=dict(n_vocab=len(voc),n_syl=int(o['n_syl']),taps=list(o['taps']),syl_taps=list(o['syl_taps']),char_head=o['char_head'],cond=bool(o['cond']),
             no_norm=bool(ck['args'].get('no_norm',False)),step=ck.get('step'),source=os.path.abspath(ckpt))
    m=_build(cfg); m.load_state_dict(ck['model']); m.eval(); del ck; gc.collect()
    q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8,inplace=True)
    os.makedirs(out)
    torch.save(q.state_dict(),os.path.join(out,'model_int8.pt'))
    json.dump(cfg,open(os.path.join(out,'config.json'),'w'),indent=1)
    json.dump(voc,open(os.path.join(out,'vocab.json'),'w',encoding='utf-8'),ensure_ascii=False)
    return cfg['step']
def _cfg(d): return json.load(open(os.path.join(d,'config.json')))
def load(d):
    cfg=_cfg(d); m=_build(cfg); m.eval()
    q=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8,inplace=True); gc.collect()
    sd=torch.load(os.path.join(d,'model_int8.pt'),map_location='cpu',weights_only=False)
    q.load_state_dict(sd); del sd; gc.collect(); q.eval(); q._fw_no_norm=cfg['no_norm']; return q
def load_lowmem(d):
    # Construction sur le peripherique meta, couches lineaires remplacees par des Linear INT8 dynamiques, sans passer par FP32.
    from torch.ao.nn.quantized.dynamic import Linear as QL
    cfg=_cfg(d)
    with torch.device('meta'):
        m=_build(cfg)
    def swap(mod):
        for n,c in mod.named_children():
            if type(c) is nn.Linear: setattr(mod,n,QL(c.in_features,c.out_features,bias_=c.bias is not None,dtype=torch.qint8))
            else: swap(c)
    swap(m); m.to_empty(device='cpu')
    sd=torch.load(os.path.join(d,'model_int8.pt'),map_location='cpu',weights_only=False)
    m.load_state_dict(sd,strict=True); del sd; gc.collect(); m.eval(); m._fw_no_norm=cfg['no_norm']; return m
def logprobs(m, w):
    w=np.asarray(w,dtype=np.float32)
    if not getattr(m,'_fw_no_norm',True): w=(w-w.mean())/np.sqrt(w.var()+1e-7)
    x=torch.from_numpy(np.ascontiguousarray(w,dtype=np.float32))[None]
    with torch.inference_mode():
        lg,fl=m(x,torch.tensor([x.shape[1]]))
        return F.log_softmax(lg[0,:int(fl[0])].float(),-1)
if __name__=='__main__':
    assert sys.argv[1]=='export'
    st=export(sys.argv[2],sys.argv[3]); print('EXPORT pas',st,'taille',os.path.getsize(os.path.join(sys.argv[3],'model_int8.pt')),flush=True)
