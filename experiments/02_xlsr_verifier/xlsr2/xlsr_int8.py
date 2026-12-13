# Chargement et inference CPU de XLS-R (Wav2Vec2ForCTC) quantifie INT8 dynamique (nn.Linear).
import os, json, gc
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
def export(ckpt, out):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    os.makedirs(out, exist_ok=True)
    cfg = Wav2Vec2Config.from_dict(ck['config']); m = Wav2Vec2ForCTC(cfg); m.load_state_dict(ck['model']); m.eval()
    voc = ck['vocab']; step = ck.get('step'); del ck; gc.collect()
    q = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=True)
    torch.save(q.state_dict(), os.path.join(out, 'model_int8.pt'))
    open(os.path.join(out, 'config.json'), 'w').write(cfg.to_json_string())
    json.dump(voc, open(os.path.join(out, 'vocab.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    return step
def load(d):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
    cfg = Wav2Vec2Config.from_dict(json.load(open(os.path.join(d, 'config.json'))))
    m = Wav2Vec2ForCTC(cfg); m.eval()
    q = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=True); gc.collect()
    sd = torch.load(os.path.join(d, 'model_int8.pt'), map_location='cpu', weights_only=False)
    q.load_state_dict(sd); del sd; gc.collect(); q.eval(); return q
def load_lowmem(d):
    # Construction sur le peripherique meta, couches lineaires remplacees par des Linear INT8 dynamiques, sans passer par FP32.
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Config
    from torch.ao.nn.quantized.dynamic import Linear as QL
    cfg = Wav2Vec2Config.from_dict(json.load(open(os.path.join(d, 'config.json'))))
    with torch.device('meta'):
        m = Wav2Vec2ForCTC(cfg)
    def swap(mod):
        for n, c in mod.named_children():
            if type(c) is nn.Linear:
                setattr(mod, n, QL(c.in_features, c.out_features, bias_=c.bias is not None, dtype=torch.qint8))
            else:
                swap(c)
    swap(m)
    m.to_empty(device='cpu')
    sd = torch.load(os.path.join(d, 'model_int8.pt'), map_location='cpu', weights_only=False)
    m.load_state_dict(sd, strict=True); del sd; gc.collect(); m.eval(); return m
def logprobs(m, w):
    w = np.asarray(w, dtype=np.float32); w = (w - w.mean()) / np.sqrt(w.var() + 1e-7)
    x = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))[None]
    with torch.inference_mode():
        return F.log_softmax(m(input_values=x).logits[0].float(), -1)
