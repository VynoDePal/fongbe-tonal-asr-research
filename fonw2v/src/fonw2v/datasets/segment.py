"""Decoupage : retrait des silences de bord (avec marge), coupe des longs passages au creux d'energie."""
from __future__ import annotations

import numpy as np


def plan_segments(n_samples, mask, e_db, scfg, frame=320, sr=16000):
    """Retourne une liste de (debut, nombre d'echantillons).

    Un passage de parole de plus de max_sec est coupe au creux d'energie lissee entre
    max(target_min, target_max/2) et target_max ; un dernier morceau trop court est fusionne.
    """
    fps = sr / frame
    m = len(mask)
    sp = np.flatnonzero(mask)
    if len(sp) == 0:
        return []
    margin = int(round(scfg["trim_margin_s"] * fps))
    a = max(0, int(sp[0]) - margin)
    b = min(m, int(sp[-1]) + 1 + margin)
    max_f = int(round(scfg["max_sec"] * fps))
    t_max = int(round(scfg["target_max_sec"] * fps))
    t_min = int(round(scfg["target_min_sec"] * fps))
    min_f = int(round(scfg["min_sec"] * fps))
    e = np.asarray(e_db, dtype=np.float64)
    sm = np.convolve(e, np.ones(5) / 5.0, mode="same") if len(e) >= 5 else e
    cuts, cur = [a], a
    while b - cur > max_f:
        hi = min(cur + t_max, b - min_f)
        lo = cur + max(t_min, t_max // 2)
        if lo >= hi:
            lo = cur + t_min
        if lo >= hi:
            break
        cut = lo + int(np.argmin(sm[lo:hi]))
        cuts.append(cut)
        cur = cut
    cuts.append(b)
    segs = [[cuts[i], cuts[i + 1]] for i in range(len(cuts) - 1)]
    if len(segs) > 1 and segs[-1][1] - segs[-1][0] < min_f:
        segs[-2][1] = segs[-1][1]
        segs.pop()
    out = []
    for s, t in segs:
        if t - s < min_f:
            continue
        start = s * frame
        end = n_samples if t == m else t * frame
        out.append((start, end - start))
    return out
