"""Donnees d'entrainement SSL : lecture des segments, lots par duree, recadrage au plus court du lot.

Comme le RawAudioDataset de fairseq (pas de remplissage), chaque lot est recadre a la longueur de son
element le plus court ; les segments sont tries par duree dans des paquets pour limiter la perte.
Aucune dependance a torch (testable sans GPU).
"""
from __future__ import annotations

import wave

import numpy as np

from fonw2v.datasets import manifest

SR = 16000


def load_rows(path):
    return list(manifest.read_tsv(path))


def read_segment(path, start, num):
    with wave.open(path, "rb") as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("format inattendu : " + path)
        w.setpos(start)
        data = w.readframes(num)
    x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    if len(x) != num:
        raise ValueError("lecture incomplete : " + path)
    return x


def normalize(x):
    return ((x - x.mean()) / np.sqrt(x.var() + 1e-5)).astype(np.float32)


def make_batches(lengths, max_batch_samples, max_items, max_crop, chunk, rng):
    """Lots d'indices ; cout d'un lot = n x min(longueur max du lot, max_crop) <= max_batch_samples."""
    order = rng.permutation(len(lengths))
    batches = []
    for c in range(0, len(order), chunk):
        part = sorted(order[c:c + chunk].tolist(), key=lambda i: (lengths[i], i))
        cur = []
        for i in part:
            cost = min(lengths[i], max_crop)
            if cur and ((len(cur) + 1) * cost > max_batch_samples or len(cur) >= max_items):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
    return batches


def epoch_plan(lengths, max_batch_samples, max_items, max_crop, chunk, seed, epoch, world, accum):
    """Lots globaux d'une epoque, melanges, tronques a un multiple de world x accum.

    Le rang r prend les lots r, r + world, ... ; le pas s utilise ses lots s x accum a (s + 1) x accum - 1.
    """
    rng = np.random.default_rng([seed, epoch])
    b = make_batches(lengths, max_batch_samples, max_items, max_crop, chunk, rng)
    perm = rng.permutation(len(b))
    b = [b[k] for k in perm]
    unit = world * accum
    return b[: len(b) // unit * unit]


def crop(xs, max_crop, rng, deterministic=False):
    length = min(min(len(x) for x in xs), max_crop)
    out = np.empty((len(xs), length), dtype=np.float32)
    for k, x in enumerate(xs):
        s = 0 if deterministic else int(rng.integers(0, len(x) - length + 1))
        out[k] = x[s:s + length]
    return out
