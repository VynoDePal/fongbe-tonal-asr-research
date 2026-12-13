# SenseVoiceSmall autonome (sans FunASR) : fbank Kaldi 80 + LFR 7/6 + CMVN am.mvn, 4 requetes (langue, evenement, emotion,
# style) prefixees, encodeur SAN-M 50+20 blocs, tete CTC. Export et chargement INT8 dynamique (nn.Linear), comme xlsr_int8.py.
import os, json, math, gc, shutil
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torchaudio.compliance.kaldi as KALDI
from sv_enc import SenseVoiceEncoderSmall
ENC = dict(output_size=512, attention_heads=4, linear_units=2048, num_blocks=50, tp_blocks=20, dropout_rate=0.1,
           positional_dropout_rate=0.1, attention_dropout_rate=0.1, input_layer='pe', normalize_before=True,
           kernel_size=11, sanm_shfit=0, selfattention_layer_type='sanm')
QUERIES = [0, 1, 2, 15]

class Head(nn.Module):
    def __init__(s, d, v):
        super().__init__(); s.ctc_lo = nn.Linear(d, v)

class SV(nn.Module):
    def __init__(s, nvoc):
        super().__init__()
        s.encoder = SenseVoiceEncoderSmall(input_size=560, **ENC)
        s.embed = nn.Embedding(16, 560)
        s.ctc = Head(512, nvoc)
    def forward(s, feats):
        q = s.embed(torch.tensor([QUERIES], dtype=torch.long)).to(feats.dtype)
        x = torch.cat([q, feats], 1); n = torch.tensor([x.shape[1]], dtype=torch.long)
        h, _ = s.encoder(x, n)
        return s.ctc.ctc_lo(h[:, 4:])

def load_cmvn(p):
    L = open(p, encoding='utf-8').read().split(chr(10)); out = {}
    for i, l in enumerate(L):
        t = l.split()
        if t and t[0] in ('<AddShift>', '<Rescale>'):
            n = L[i + 1].split(); assert n[0] == '<LearnRateCoef>' and n[2] == '[' and n[-1] == ']', n[:3]
            out[t[0]] = torch.tensor([float(v) for v in n[3:-1]], dtype=torch.float32)
    assert out['<AddShift>'].numel() == 560 and out['<Rescale>'].numel() == 560
    return out['<AddShift>'], out['<Rescale>']

def features(w, cmvn):
    x = torch.as_tensor(np.ascontiguousarray(w, dtype=np.float32)) * 32768.0
    fb = KALDI.fbank(x[None], num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, energy_floor=0.0,
                     window_type='hamming', sample_frequency=16000, snip_edges=True)
    T = fb.shape[0]; m, n = 7, 6; tl = math.ceil(T / n)
    xp = torch.cat([fb[:1].repeat(3, 1), fb, fb[-1:].repeat(m, 1)])
    fr = xp.unfold(0, m, n).permute(0, 2, 1).reshape(-1, 80 * m)[:tl]
    return ((fr + cmvn[0]) * cmvn[1])[None]

def logprobs(m, cmvn, w):
    with torch.inference_mode():
        return F.log_softmax(m(features(w, cmvn))[0].float(), -1)

def load_src(src):
    sd = torch.load(os.path.join(src, 'model.pt'), map_location='cpu', weights_only=True)
    for k in ('state_dict', 'model'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict): sd = sd[k]
    return {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}

def export(sd, vocab_json, out, src):
    voc = json.load(open(vocab_json, encoding='utf-8'))
    m = SV(len(voc)); keep = {k: v for k, v in sd.items() if not k.startswith('ctc.')}
    mk = m.load_state_dict(keep, strict=False)
    assert not mk.unexpected_keys, mk.unexpected_keys
    assert sorted(mk.missing_keys) == ['ctc.ctc_lo.bias', 'ctc.ctc_lo.weight'], mk.missing_keys
    g = torch.Generator().manual_seed(20261207)
    with torch.no_grad():
        m.ctc.ctc_lo.weight.normal_(0, 0.02, generator=g); m.ctc.ctc_lo.bias.zero_()
    m.eval(); q = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=True)
    os.makedirs(out)
    torch.save(q.state_dict(), os.path.join(out, 'model_int8.pt'))
    json.dump(dict(nvoc=len(voc), enc=ENC, queries=QUERIES, tete='36 symboles non entrainee (mesure de frugalite)'),
              open(os.path.join(out, 'config.json'), 'w'))
    json.dump(voc, open(os.path.join(out, 'vocab.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    shutil.copyfile(os.path.join(src, 'am.mvn'), os.path.join(out, 'am.mvn'))

def load_lowmem(d):
    from torch.ao.nn.quantized.dynamic import Linear as QL
    cfg = json.load(open(os.path.join(d, 'config.json')))
    with torch.device('meta'):
        m = SV(cfg['nvoc'])
    def swap(mod):
        for n, c in mod.named_children():
            if type(c) is nn.Linear:
                setattr(mod, n, QL(c.in_features, c.out_features, bias_=c.bias is not None, dtype=torch.qint8))
            else:
                swap(c)
    swap(m); m.to_empty(device='cpu')
    sd = torch.load(os.path.join(d, 'model_int8.pt'), map_location='cpu', weights_only=False)
    m.load_state_dict(sd, strict=True); del sd; gc.collect(); m.eval()
    return m, load_cmvn(os.path.join(d, 'am.mvn'))
