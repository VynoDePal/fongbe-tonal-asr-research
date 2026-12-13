# SenseVoiceSmall affine fongbe (train_sv.py) : classe SVFon identique a l'entrainement, construction depuis best.pt,
# export et chargement INT8 dynamique (nn.Linear), log-probabilites CPU. Sans FunASR.
import os, json, gc, shutil
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import sv_int8 as SVI
from sv_enc import sequence_mask
D = 512

class SVFon(nn.Module):
    def __init__(s, nvoc, nsyl, taps):
        super().__init__()
        s.encoder = SVI.SenseVoiceEncoderSmall(input_size=560, **SVI.ENC)
        s.embed = nn.Embedding(16, 560)
        s.up = nn.Linear(D, 2 * D); s.up_norm = nn.LayerNorm(D); s.head = nn.Linear(D, nvoc)
        s.syl_norm = nn.LayerNorm(D); s.syl_head = nn.Linear(D, nsyl); s.syl_cond = nn.Linear(nsyl, D)
        s.taps = tuple(int(t) for t in taps)
        s.register_buffer('qids', torch.tensor([SVI.QUERIES], dtype=torch.long), persistent=False)
    def forward(s, x, n):
        B = x.shape[0]; enc = s.encoder
        q = s.embed(s.qids.expand(B, -1)).to(x.dtype)
        x = torch.cat([q, x], 1); n = n + 4
        masks = sequence_mask(n, maxlen=x.shape[1], device=x.device)[:, None, :]
        keep = masks.transpose(1, 2)
        x = x * enc.output_size() ** 0.5
        x = enc.embed(x)
        layers = list(enc.encoders0) + list(enc.encoders) + list(enc.tp_encoders); n1 = len(enc.encoders0) + len(enc.encoders)
        syl = []
        for i, Lr in enumerate(layers):
            x = Lr(x, masks)[0]
            if i + 1 == n1: x = enc.after_norm(x)
            if i + 1 in s.taps:
                sl = s.syl_head(s.syl_norm(x)); syl.append(sl[:, 4:])
                x = x + (s.syl_cond(torch.softmax(sl.float(), -1)) * keep).to(x.dtype)
        x = enc.tp_norm(x)
        h = x[:, 4:]; T = h.shape[1]; Dd = h.shape[-1]
        u = s.up(h).reshape(B, T, 2, Dd).reshape(B, 2 * T, Dd)
        return s.head(s.up_norm(u)), 2 * (n - 4), syl

def build(ck):
    c = ck['config']; m = SVFon(len(ck['vocab']), c['syl_n'], c['syl_taps'])
    m.load_state_dict(ck['model'], strict=True); return m.eval()

def logprobs(m, cmvn, w):
    x = SVI.features(w, cmvn); n = torch.tensor([x.shape[1]], dtype=torch.long)
    with torch.inference_mode():
        lg, _, _ = m(x, n)
    return F.log_softmax(lg[0].float(), -1)

def load_lowmem(d):
    from torch.ao.nn.quantized.dynamic import Linear as QL
    cfg = json.load(open(os.path.join(d, 'config.json')))
    with torch.device('meta'):
        m = SVFon(cfg['nvoc'], cfg['syl_n'], cfg['syl_taps'])
    def swap(mod):
        for nm, c in mod.named_children():
            if type(c) is nn.Linear:
                setattr(mod, nm, QL(c.in_features, c.out_features, bias_=c.bias is not None, dtype=torch.qint8))
            else:
                swap(c)
    swap(m); m.to_empty(device='cpu')
    m.qids = torch.tensor([SVI.QUERIES], dtype=torch.long)
    sd = torch.load(os.path.join(d, 'model_int8.pt'), map_location='cpu', weights_only=False)
    m.load_state_dict(sd, strict=True); del sd; gc.collect(); m.eval()
    return m, SVI.load_cmvn(os.path.join(d, 'am.mvn'))

def export(ckpt, out, src):
    assert not os.path.exists(out), out
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    m = build(ck); voc = ck['vocab']; cfg = ck['config']; step = ck.get('step'); del ck; gc.collect()
    cm = SVI.load_cmvn(os.path.join(src, 'am.mvn'))
    w = (0.05 * np.random.default_rng(0).standard_normal(16000 * 8)).astype(np.float32)
    a = logprobs(m, cm, w)
    q = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=False)
    b = logprobs(q, cm, w)
    print('EXPORT pas', step, 'trames', a.shape[0], 'ecart_moyen_proba_fp32_int8 %.5f' % float((a.exp() - b.exp()).abs().mean()), flush=True)
    os.makedirs(out)
    torch.save(q.state_dict(), os.path.join(out, 'model_int8.pt'))
    json.dump(dict(nvoc=len(voc), syl_n=cfg['syl_n'], syl_taps=list(cfg['syl_taps']), step=step), open(os.path.join(out, 'config.json'), 'w'))
    json.dump(voc, open(os.path.join(out, 'vocab.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    shutil.copyfile(os.path.join(src, 'am.mvn'), os.path.join(out, 'am.mvn'))
    tot = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
    m2, c2 = load_lowmem(out); c = logprobs(m2, c2, w)
    print('TAILLE %.1f Mo' % (tot / 1e6), 'RECHARGE ecart_max %.6f' % float((c - b).abs().max()), flush=True)
