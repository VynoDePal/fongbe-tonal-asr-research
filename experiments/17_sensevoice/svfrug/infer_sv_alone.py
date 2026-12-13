#!/usr/bin/env python
# Mesure de frugalite : SenseVoiceSmall INT8 seul (fbank + encodeur + tete 36 non entrainee, glouton), 1 thread, tranches de 20 s.
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import csv, json, argparse, unicodedata
import numpy as np, torch, soundfile as sf
torch.set_num_threads(1)
import sv_int8 as SV
def read(p):
    w, sr = sf.read(p, dtype='float32')
    if w.ndim > 1: w = w.mean(1)
    if sr != 16000:
        import torchaudio.functional as AF
        w = AF.resample(torch.from_numpy(np.ascontiguousarray(w)), sr, 16000).numpy()
    return w
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True); ap.add_argument('--root', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--weights', required=True); ap.add_argument('--chunk-sec', type=float, default=20.0)
    a = ap.parse_args()
    m, cmvn = SV.load_lowmem(a.weights); voc = json.load(open(os.path.join(a.weights, 'vocab.json'), encoding='utf-8'))
    rows = list(csv.DictReader(open(a.csv, encoding='utf-8-sig'))); step = int(a.chunk_sec * 16000); res = []
    for r in rows:
        x = read(os.path.join(a.root, r['audio_path'])); pieces = []
        for s0 in range(0, max(len(x), 1), step):
            seg = x[s0:s0 + step]
            if len(seg) < 800: continue
            s = []; prev = -1
            for i in SV.logprobs(m, cmvn, seg).argmax(-1).tolist():
                if i != prev and i != 0: s.append(voc[i])
                prev = i
            pieces.append(''.join(s))
        res.append(unicodedata.normalize('NFC', ' '.join(' '.join(pieces).split())))
    with open(a.output, 'w', encoding='utf-8', newline='') as f:
        wr = csv.writer(f); wr.writerow(['id', 'transcription'])
        for r, t in zip(rows, res): wr.writerow([r['id'], t])
if __name__ == '__main__': main()
