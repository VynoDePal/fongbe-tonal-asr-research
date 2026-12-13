# Controle du chargeur autonome sur les exemples fournis (tete d origine, FP32 puis INT8), puis export de la tete 36 INT8.
# Usage : sv_check_export.py DOSSIER_SENSEVOICE vocab.json SORTIE
import os, sys, json, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, soundfile as sf
import sv_int8 as SV
torch.set_num_threads(4)
src, vocab_json, out = sys.argv[1:4]
assert not os.path.exists(out), out
sd = SV.load_src(src); nv = sd['ctc.ctc_lo.weight'].shape[0]
m = SV.SV(nv); m.load_state_dict(sd, strict=True); m.eval()
print('CLES', len(sd), 'vocab_origine', nv, 'parametres %.1fM' % (sum(p.numel() for p in m.parameters()) / 1e6), flush=True)
cmvn = SV.load_cmvn(os.path.join(src, 'am.mvn'))
sp = None
try:
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(src, 'chn_jpn_yue_eng_ko_spectok.bpe.model'))
except Exception as e:
    print('SPM_ABSENT', type(e).__name__)
q = torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=False)
def greedy(lp):
    out = []; prev = -1
    for i in lp.argmax(-1).tolist():
        if i != prev and i != 0: out.append(i)
        prev = i
    return out
def dec(ids):
    if sp is None: return str(ids[:30])
    try: return sp.decode(ids)[:300]
    except Exception as e: return 'DECODE_KO ' + type(e).__name__
for f in sorted(glob.glob(os.path.join(src, 'example', '*'))):
    try:
        w, sr = sf.read(f, dtype='float32')
    except Exception as e:
        print('EXEMPLE_ILLISIBLE', os.path.basename(f), type(e).__name__); continue
    if w.ndim > 1: w = w.mean(1)
    if sr != 16000:
        import torchaudio.functional as AF
        w = AF.resample(torch.from_numpy(np.ascontiguousarray(w)), sr, 16000).numpy()
    t0 = time.time(); lp = SV.logprobs(m, cmvn, w); t1 = time.time(); lq = SV.logprobs(q, cmvn, w); t2 = time.time()
    a = greedy(lp); b = greedy(lq); d = len(w) / 16000
    print('EXEMPLE', os.path.basename(f), 'duree %.1fs' % d, 'trames', lp.shape[0], 'trames/s %.2f' % (lp.shape[0] / d),
          'temps_fp32 %.2fs int8 %.2fs (4 threads)' % (t1 - t0, t2 - t1))
    print('FP32', dec(a)); print('INT8', dec(b))
    print('ACCORD', a == b, 'ecart_max_logprob %.3f' % float((lp - lq).abs().max()), flush=True)
del m, q
SV.export(sd, vocab_json, out, src)
tot = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out))
print('EXPORT', out, 'TAILLE %.1f Mo' % (tot / 1e6), {f: os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)})
m2, c2 = SV.load_lowmem(out)
lp = SV.logprobs(m2, c2, 1e-3 * np.random.default_rng(0).standard_normal(160000).astype(np.float32))
print('RECHARGE_OK', tuple(lp.shape), 'trames/s', lp.shape[0] / 10.0)
