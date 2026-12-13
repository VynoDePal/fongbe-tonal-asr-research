"""Quasi-doublons acoustiques : correlation de Pearson des enveloppes d'energie de meme longueur."""
from __future__ import annotations

import numpy as np


def _normalize(env):
    e = np.asarray(env, dtype=np.float32)
    z = e - e.mean(axis=1, keepdims=True)
    s = z.std(axis=1, keepdims=True)
    ok = s[:, 0] > 1e-3          # enveloppe quasi constante : correlation sans sens
    return z / np.maximum(s, 1e-3), ok


def near_duplicates_across(a, b, thr, chunk=1024):
    za, oka = _normalize(a)
    zb, okb = _normalize(b)
    m = za.shape[1]
    out = []
    if m == 0:
        return out
    for s in range(0, len(za), chunk):
        c = za[s:s + chunk] @ zb.T / m
        ii, jj = np.nonzero(c >= thr)
        for i, j in zip(ii, jj):
            if oka[s + i] and okb[j]:
                out.append((int(s + i), int(j), float(c[i, j])))
    return out


def near_duplicates_within(e, thr, chunk=1024):
    z, ok = _normalize(e)
    m = z.shape[1]
    out = []
    if m == 0:
        return out
    for s in range(0, len(z), chunk):
        c = z[s:s + chunk] @ z.T / m
        ii, jj = np.nonzero(c >= thr)
        for i, j in zip(ii, jj):
            a = s + i
            if a < j and ok[a] and ok[j]:
                out.append((int(a), int(j), float(c[i, j])))
    return out
