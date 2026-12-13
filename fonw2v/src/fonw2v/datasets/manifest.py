"""Manifests TSV (entrainement) et Parquet (analyse et tracabilite)."""
from __future__ import annotations

import os

TSV_COLUMNS = ("segment_id", "audio_path", "start_sample", "num_samples", "duration", "source", "group", "split")


def write_tsv(path, rows):
    with open(path, "x", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(TSV_COLUMNS) + "\n")
        for r in rows:
            handle.write("\t".join(str(r[c]) for c in TSV_COLUMNS) + "\n")


def read_tsv(path):
    with open(path, encoding="utf-8") as handle:
        header = tuple(handle.readline().rstrip("\n").split("\t"))
        if header != TSV_COLUMNS:
            raise ValueError(f"en-tete inattendu dans {path}: {header}")
        for line in handle:
            r = dict(zip(header, line.rstrip("\n").split("\t")))
            r["start_sample"] = int(r["start_sample"])
            r["num_samples"] = int(r["num_samples"])
            r["duration"] = float(r["duration"])
            yield r


def write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if os.path.exists(path):
        raise FileExistsError(path)
    keys, seen = [], set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    pq.write_table(pa.table({k: [r.get(k) for r in rows] for k in keys}), path)
