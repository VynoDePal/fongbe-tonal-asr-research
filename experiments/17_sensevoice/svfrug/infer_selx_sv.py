#!/usr/bin/env python
# Mesure de frugalite uniquement : passe 1 identique a infer_selx_sc.py (a3h INT8 + KenLM), puis SenseVoiceSmall INT8 (tete 36
# non entrainee). --mode replace : SenseVoice remplace XLS-R sur les memes tranches ambigues (sel.json).
# --mode add : verification XLS-R inchangee, puis SenseVoice passe sur TOUTES les tranches (pire cas d un second systeme).
# Les scores SenseVoice sont calcules mais ne modifient aucun choix (tete non entrainee).
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infer_w2v_sc as W
import xlsr_int8 as X
import sv_int8 as SV
from infer_selx_sc import exact, ver_lp, LN10
import csv, json, argparse, unicodedata, gc
import numpy as np, torch
torch.set_num_threads(1)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True); ap.add_argument('--root', required=True); ap.add_argument('--output', required=True)
    ap.add_argument('--weights', required=True); ap.add_argument('--kd', required=True); ap.add_argument('--sv', required=True)
    ap.add_argument('--mode', choices=['replace', 'add'], required=True); ap.add_argument('--chunk-sec', type=float, default=20.0)
    ap.add_argument('--stats', default='')
    a = ap.parse_args()
    from transformers import SeamlessM4TFeatureExtractor
    from pyctcdecode import build_ctcdecoder
    import kenlm
    voc = json.load(open(os.path.join(a.weights, 'vocab.json'), encoding='utf-8')); SYM = {s: i for i, s in enumerate(voc)}
    assert json.load(open(os.path.join(a.sv, 'vocab.json'), encoding='utf-8')) == voc
    sel = json.load(open(os.path.join(a.kd, 'sel.json'), encoding='utf-8'))
    c = json.load(open(os.path.join(a.weights, 'lm.json'), encoding='utf-8')); beam = c.get('beam', 32); K = sel.get('K', 16)
    uni = open(os.path.join(a.weights, c['unigrams']), encoding='utf-8').read().split(); US = set(uni)
    dec = build_ctcdecoder([''] + voc[1:], kenlm_model_path=os.path.join(a.weights, c['kenlm']), unigrams=uni, alpha=c['alpha'], beta=c['beta']); del uni
    klm = kenlm.Model(os.path.join(a.weights, c['kenlm']))
    fe = SeamlessM4TFeatureExtractor.from_pretrained(a.weights)
    m = W.load_model(a.weights)
    rows = list(csv.DictReader(open(a.csv, encoding='utf-8-sig')))
    step = int(a.chunk_sec * 16000); PIECES = []; PEND = []
    with torch.inference_mode():
        for ri, r in enumerate(rows):
            x = W.read_wav(os.path.join(a.root, r['audio_path'])); pieces = []
            for s0 in range(0, max(len(x), 1), step):
                seg = x[s0:s0 + step]
                if len(seg) < 800: continue
                lp = W.logprobs(m, fe, seg)
                texts = []; comb = []
                for b in dec.decode_beams(lp.numpy(), beam_width=beam):
                    t = ' '.join(b[0].split())
                    if t in texts: continue
                    texts.append(t); comb.append(float(b[-1]))
                    if len(texts) >= K: break
                pieces.append(texts[0] if texts else '')
                if len(texts) > 1 and comb[0] - comb[1] <= sel['margin_max']:
                    ctc = exact(torch.log_softmax(lp.double(), -1), texts, SYM)
                    base = []
                    for t, cs in zip(texts, ctc):
                        ws = t.split(); noov = sum(1 for w in ws if w not in US)
                        lmu = LN10 * (klm.score(t, bos=True, eos=True) - 10.0 * noov)
                        base.append(float(cs) + sel['a'] * lmu + sel['b'] * len(ws))
                    if sel.get('mode') == 'beam': base = [float(v) for v in comb]
                    PEND.append((ri, len(pieces) - 1, s0, texts, base))
            PIECES.append(pieces); W._trim()
    del m, fe, dec, klm; gc.collect(); W._trim()
    changed = 0; audio_v = 0.0; audio_sv = 0.0; scored = 0
    if a.mode == 'add' and PEND:
        km = X.load_lowmem(a.kd); gc.collect(); W._trim(); cache = (-1, None)
        with torch.inference_mode():
            for ri, pi, s0, texts, base in PEND:
                if cache[0] != ri: cache = (ri, W.read_wav(os.path.join(a.root, rows[ri]['audio_path'])))
                seg = cache[1][s0:s0 + step]; audio_v += len(seg) / 16000
                v = exact(ver_lp(km, seg), texts, SYM)
                sc = np.array(base) + sel['lam'] * v; j = int(np.argmax(sc))
                if j != 0: changed += 1
                PIECES[ri][pi] = texts[j]; W._trim()
        del km, cache; gc.collect(); W._trim()
    sm, cmvn = SV.load_lowmem(a.sv); gc.collect(); W._trim()
    with torch.inference_mode():
        if a.mode == 'replace':
            cache = (-1, None)
            for ri, pi, s0, texts, base in PEND:
                if cache[0] != ri: cache = (ri, W.read_wav(os.path.join(a.root, rows[ri]['audio_path'])))
                seg = cache[1][s0:s0 + step]; audio_sv += len(seg) / 16000
                v = exact(torch.log_softmax(SV.logprobs(sm, cmvn, seg).double(), -1), texts, SYM); scored += 1
                _ = np.array(base) + sel['lam'] * v
                W._trim()
        else:
            P = {(ri, s0): texts for ri, pi, s0, texts, base in PEND}
            for ri, r in enumerate(rows):
                x = W.read_wav(os.path.join(a.root, r['audio_path']))
                for s0 in range(0, max(len(x), 1), step):
                    seg = x[s0:s0 + step]
                    if len(seg) < 800: continue
                    lp = SV.logprobs(sm, cmvn, seg); audio_sv += len(seg) / 16000
                    t = P.get((ri, s0))
                    if t: exact(torch.log_softmax(lp.double(), -1), t, SYM); scored += 1
                W._trim()
    with open(a.output, 'w', encoding='utf-8', newline='') as f:
        wr = csv.writer(f); wr.writerow(['id', 'transcription'])
        for r, p in zip(rows, PIECES): wr.writerow([r['id'], unicodedata.normalize('NFC', ' '.join(' '.join(p).split()))])
    if a.stats: json.dump(dict(tranches_ambigues=len(PEND), choix_xlsr_modifies=changed, audio_xlsr_s=round(audio_v, 1),
                               audio_sv_s=round(audio_sv, 1), tranches_scorees_sv=scored), open(a.stats, 'w'))
if __name__ == '__main__': main()
