"""Lecture des sources du corpus SSL.

Les colonnes de transcription sont retirees des la lecture : la phase SSL ne les voit jamais.
"""
from __future__ import annotations

import collections
import csv
import os

TEXT_COLUMNS = frozenset({"transcription", "text", "sentence", "target"})


def read_rows(csv_path):
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            yield {k: v for k, v in row.items() if k not in TEXT_COLUMNS}


def matches(row, rule):
    return row.get(rule["column"], "") == str(rule["equals"])


def validation_speakers(spec):
    return {row["speaker_id"] for row in read_rows(spec["csv"]) if matches(row, spec)}


def join_path(root, path):
    return path if os.path.isabs(path) or not root else os.path.join(root, path)


def load_candidates(cfg):
    val_spk = validation_speakers(cfg["validation_speakers_from"])
    cands, stats = [], {}
    for src in cfg["sources"]:
        st = collections.Counter()
        for row in read_rows(src["csv"]):
            st["lignes"] += 1
            if any(matches(row, r) for r in src.get("exclude", [])):
                st["exclu_regle_source"] += 1
                continue
            spk = row.get("speaker_id", "")
            if spk and spk in val_spk:
                st["exclu_locuteur_validation"] += 1
                continue
            key = row.get(src["group"], "")
            group = src.get("group_prefix", "") + key if key else src["name"] + ":" + row["id"]
            dur = row.get("duration")
            cands.append(dict(
                uid=src["name"] + ":" + row["id"], source=src["name"], id=row["id"],
                path=join_path(src.get("audio_root", ""), row["audio_path"]), speaker_id=spk, group=group,
                licence=src["licence"], declared_duration=float(dur) if dur else None))
            st["candidats"] += 1
        stats[src["name"]] = dict(st)
    return cands, stats, val_spk


def load_protected(cfg):
    out = []
    for p in cfg["protected"]:
        for row in read_rows(p["csv"]):
            if "only" in p and not matches(row, p["only"]):
                continue
            out.append(dict(uid=p["name"] + ":" + row["id"], source=p["name"],
                            path=join_path(p.get("audio_root", ""), row["audio_path"])))
    return out
