#!/usr/bin/env python3
"""Phase 2 FonW2V : controles du corpus SSL produit par prepare_dataset.py (lecture seule)."""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "src")))

import numpy as np  # noqa: E402

from fonw2v.datasets import manifest, sources  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--sample-read", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with open(os.path.join(a.corpus, "report.json"), encoding="utf-8") as handle:
        rep = json.load(handle)
    cfg = rep["config"]
    seg = cfg["segment"]
    errs, warn = [], collections.Counter()
    rows = {k: list(manifest.read_tsv(os.path.join(a.corpus, k + ".tsv"))) for k in cfg["split"]["ratios"]}
    allr = [r for k in rows for r in rows[k]]
    ids = collections.Counter(r["segment_id"] for r in allr)
    dup = [i for i, n in ids.items() if n > 1]
    if dup:
        errs.append("segment_id en double : %d" % len(dup))
    for k, rs in rows.items():
        bad = sum(1 for r in rs if r["split"] != k)
        if bad:
            errs.append("%d lignes de %s avec un autre split" % (bad, k))
    bad_d = sum(1 for r in allr if abs(r["duration"] - r["num_samples"] / 16000) > 1e-3)
    bad_r = sum(1 for r in allr if r["duration"] < seg["min_sec"] - 1e-6 or r["duration"] > seg["max_sec"] + 0.05)
    if bad_d:
        errs.append("duree incoherente : %d" % bad_d)
    if bad_r:
        errs.append("duree hors bornes : %d" % bad_r)
    gs = collections.defaultdict(set)
    for r in allr:
        gs[r["group"]].add(r["split"])
    multi = [g for g, s in gs.items() if len(s) > 1]
    if multi:
        errs.append("groupes dans plusieurs splits : %d" % len(multi))
    prot = {os.path.realpath(p["path"]) for p in sources.load_protected(cfg)}
    paths = {os.path.realpath(r["audio_path"]) for r in allr}
    inter = paths & prot
    if inter:
        errs.append("fichiers proteges dans le corpus : %d" % len(inter))
    import pyarrow.parquet as pq
    spk = set(pq.read_table(os.path.join(a.corpus, "segments.parquet"), columns=["speaker_id"]).column("speaker_id").to_pylist())
    vs = sources.validation_speakers(cfg["validation_speakers_from"])
    if spk & vs:
        errs.append("locuteurs de validation dans le corpus : %d" % len(spk & vs))
    for k, rs in rows.items():
        hh = round(sum(r["duration"] for r in rs) / 3600, 2)
        if abs(hh - rep["splits"][k]["hours"]) > 0.02:
            errs.append("heures %s : manifest %.2f, rapport %.2f" % (k, hh, rep["splits"][k]["hours"]))
    sample = random.Random(a.seed).sample(allr, min(a.sample_read, len(allr)))
    for r in sample:
        try:
            with wave.open(r["audio_path"], "rb") as w:
                if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
                    errs.append("format inattendu : " + r["segment_id"])
                    continue
                if r["start_sample"] + r["num_samples"] > w.getnframes():
                    errs.append("segment hors fichier : " + r["segment_id"])
                    continue
                w.setpos(r["start_sample"])
                x = np.frombuffer(w.readframes(r["num_samples"]), dtype="<i2").astype(np.float32) / 32768
        except Exception as exc:
            errs.append("lecture %s : %s" % (r["segment_id"], type(exc).__name__))
            continue
        if len(x) != r["num_samples"]:
            errs.append("lecture incomplete : " + r["segment_id"])
        elif 10 * np.log10(float((x.astype(np.float64) ** 2).mean()) + 1e-10) < -60:
            warn["segment_tres_faible"] += 1
    res = dict(segments=len(allr), heures={k: round(sum(r["duration"] for r in rs) / 3600, 2) for k, rs in rows.items()},
               groupes=len(gs), segments_lus=len(sample), avertissements=dict(warn), erreurs=len(errs))
    print(json.dumps(res, ensure_ascii=False))
    if errs:
        print("VALIDATION_KO")
        for e in errs[:30]:
            print(" -", e)
        sys.exit(1)
    print("VALIDATION_OK")


if __name__ == "__main__":
    main()
