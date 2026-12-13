#!/usr/bin/env python3
"""Phase 2 FonW2V : preparation du corpus SSL. Sources en lecture seule, transcriptions jamais lues.

Etapes : lecture des sources et des benchmarks proteges, analyse audio en parallele (reprise par shards),
doublons exacts puis quasi-doublons (contre les benchmarks, puis entre candidats), decoupage,
repartition par groupe, manifests TSV et Parquet, rapport JSON et Markdown.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pickle
import random
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "src")))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from fonw2v.datasets import audio_qc, dedup, manifest, sources, split  # noqa: E402

SR = 16000
OUTPUTS = ("train.tsv", "valid.tsv", "holdout.tsv", "segments.parquet", "files.parquet", "report.json", "report.md")
FEAT_KEYS = ("status", "error", "sr", "channels", "sampwidth", "num_samples", "duration", "sha1", "peak_abs_db",
             "rms_db", "dc", "clip_ratio", "snr_db", "speech_ratio", "speech_s", "lead_silence_s",
             "trail_silence_s", "max_internal_silence_s", "mod_ratio", "flatness", "floor_db", "thr_db", "flags")
_CFG = None


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def _init(cfg):
    global _CFG
    _CFG = cfg


def _job(item):
    kind, uid, path = item
    feat, env = audio_qc.analyze(path, _CFG, protected=(kind == "p"))
    return uid, feat, env


def analyze_all(cfg, items, work, workers, shard_size):
    os.makedirs(work, exist_ok=True)
    feats, envs = {}, {}
    shards = [items[i:i + shard_size] for i in range(0, len(items), shard_size)]
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(cfg,)) as pool:
        for k, sh in enumerate(shards):
            fp = os.path.join(work, "shard_%05d.pkl" % k)
            uids = [u for _, u, _ in sh]
            if os.path.exists(fp):
                with open(fp, "rb") as handle:
                    d = pickle.load(handle)
                if d["uids"] != uids:
                    raise SystemExit("shard incoherent avec la configuration actuelle : " + fp)
            else:
                d = dict(uids=uids, results=list(pool.imap(_job, sh, chunksize=16)))
                tmp = fp + ".tmp"
                with open(tmp, "wb") as handle:
                    pickle.dump(d, handle, protocol=4)
                os.replace(tmp, fp)
            for uid, feat, env in d["results"]:
                feats[uid] = feat
                envs[uid] = env
            log("shard", k + 1, "/", len(shards), "fichiers", len(feats), "%.0fs" % (time.time() - t0))
    return feats, envs


def pct(values, qs=(5, 25, 50, 75, 95)):
    v = [float(x) for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return {"p%d" % q: round(float(np.percentile(v, q)), 3) for q in qs} if v else {}


def h(seconds):
    return round(seconds / 3600.0, 2)


def decide_files(cfg, cands, prot, feats, envs):
    order = {s["name"]: i for i, s in enumerate(cfg["sources"])}
    cands.sort(key=lambda c: (order[c["source"]], c["id"]))
    prot_paths = {os.path.realpath(p["path"]) for p in prot}
    prot_sha = {feats[p["uid"]]["sha1"] for p in prot if "sha1" in feats[p["uid"]]}
    seen = {}
    for c in cands:
        f = feats[c["uid"]]
        c["dup_of"] = ""
        if os.path.realpath(c["path"]) in prot_paths:
            c["decision"], c["reason"] = "drop", "chemin_protege"
        elif f["status"] != "ok":
            c["decision"], c["reason"] = "drop", f["status"]
        elif f["sha1"] in prot_sha:
            c["decision"], c["reason"] = "drop", "doublon_exact_protege"
        elif f["sha1"] in seen:
            c["decision"], c["reason"], c["dup_of"] = "drop", "doublon_exact", seen[f["sha1"]]
        else:
            seen[f["sha1"]] = c["uid"]
            c["decision"], c["reason"] = f["decision"], f["reason"]
    thr = cfg["dedup"]["near_dup_corr"]
    plen = collections.defaultdict(list)
    for p in prot:
        if envs.get(p["uid"]) is not None:
            plen[feats[p["uid"]]["num_samples"]].append(p["uid"])
    by_len = collections.defaultdict(list)
    for c in cands:
        if c["decision"] == "keep":
            by_len[feats[c["uid"]]["num_samples"]].append(c)
    for n, group in by_len.items():
        if n in plen:
            a = np.stack([envs[c["uid"]] for c in group]).astype(np.float32)
            b = np.stack([envs[u] for u in plen[n]]).astype(np.float32)
            for i, j, _ in dedup.near_duplicates_across(a, b, thr):
                if group[i]["decision"] == "keep":
                    group[i].update(decision="drop", reason="quasi_doublon_protege", dup_of=plen[n][j])
        live = [c for c in group if c["decision"] == "keep"]
        if len(live) > 1:
            e = np.stack([envs[c["uid"]] for c in live]).astype(np.float32)
            for i, j, _ in sorted(dedup.near_duplicates_within(e, thr)):
                if live[i]["decision"] == "keep" and live[j]["decision"] == "keep":
                    live[j].update(decision="drop", reason="quasi_doublon", dup_of=live[i]["uid"])


def build_segments(cfg, cands, feats):
    segs = []
    for c in cands:
        f = feats[c["uid"]]
        c["kept_s"], c["n_segments"] = 0.0, 0
        if c["decision"] != "keep":
            continue
        for k, (st, ns) in enumerate(f["segments"]):
            segs.append(dict(segment_id="%s#%d" % (c["uid"], k), audio_path=c["path"], start_sample=int(st),
                             num_samples=int(ns), duration=round(ns / SR, 4), source=c["source"], group=c["group"],
                             file_uid=c["uid"], speaker_id=c["speaker_id"], licence=c["licence"],
                             flags=f.get("flags", ""), snr_db=f.get("snr_db"), speech_ratio=f.get("speech_ratio")))
            c["kept_s"] += ns / SR
            c["n_segments"] += 1
    groups = {}
    for s in segs:
        g = groups.setdefault(s["group"], dict(hours=0.0, by_source=collections.Counter()))
        g["hours"] += s["duration"] / 3600
        g["by_source"][s["source"]] += s["duration"] / 3600
    assign = split.assign_splits(groups, cfg["split"]["ratios"], cfg["seed"], cfg["split"]["max_group_frac"],
                                 forced=cfg["split"].get("force_groups"))
    for s in segs:
        s["split"] = assign[s["group"]]
    for c in cands:
        c["split"] = assign.get(c["group"], "") if c["decision"] == "keep" else ""
    return segs, groups


def make_report(cfg, args, cands, prot, feats, segs, src_stats, val_spk, elapsed):
    rep = dict(version=cfg["version"], sample=args.sample, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               elapsed_s=round(elapsed), config=cfg, source_rows=src_stats, validation_speakers=len(val_spk))
    per = collections.OrderedDict()
    for s in cfg["sources"]:
        per[s["name"]] = dict(licence=s["licence"], upstream_filter=s.get("upstream_filter", ""), files=0, declared_h=0.0,
                               read_h=0.0, kept_files=0, segment_h=0.0, segments=0, drops=collections.Counter(),
                               drop_h=collections.Counter(), flags=collections.Counter(), duration_mismatch=0)
    for c in cands:
        p = per[c["source"]]
        f = feats[c["uid"]]
        p["files"] += 1
        p["declared_h"] += (c["declared_duration"] or 0.0) / 3600
        d = f.get("duration") or 0.0
        p["read_h"] += d / 3600
        if c["declared_duration"] is not None and f.get("duration") is not None and abs(c["declared_duration"] - d) > 0.05:
            p["duration_mismatch"] += 1
        if c["decision"] == "keep":
            p["kept_files"] += 1
            p["segment_h"] += c["kept_s"] / 3600
            p["segments"] += c["n_segments"]
            for fl in filter(None, (f.get("flags") or "").split(",")):
                p["flags"][fl] += 1
        else:
            p["drops"][c["reason"]] += 1
            p["drop_h"][c["reason"]] += d / 3600
    for p in per.values():
        for k in ("declared_h", "read_h", "segment_h"):
            p[k] = round(p[k], 2)
        p["drops"] = dict(p["drops"])
        p["drop_h"] = {k: round(v, 2) for k, v in p["drop_h"].items()}
        p["flags"] = dict(p["flags"])
    rep["sources"] = per
    rep["totals"] = dict(files=len(cands), declared_h=round(sum(p["declared_h"] for p in per.values()), 2),
                         read_h=round(sum(p["read_h"] for p in per.values()), 2),
                         kept_files=sum(p["kept_files"] for p in per.values()),
                         segment_h=round(sum(s["duration"] for s in segs) / 3600, 2), segments=len(segs))
    sp = collections.OrderedDict((k, dict(hours=0.0, segments=0, groups=set(), by_source=collections.Counter()))
                                 for k in cfg["split"]["ratios"])
    for s in segs:
        x = sp[s["split"]]
        x["hours"] += s["duration"] / 3600
        x["segments"] += 1
        x["groups"].add(s["group"])
        x["by_source"][s["source"]] += s["duration"] / 3600
    rep["splits"] = {k: dict(hours=round(v["hours"], 2), segments=v["segments"], groups=len(v["groups"]),
                             by_source={a: round(b, 2) for a, b in v["by_source"].items()}) for k, v in sp.items()}
    bins = [(0, 3), (3, 5), (5, 10), (10, 15), (15, 20.1)]
    rep["segment_duration_hist"] = {"%g-%g s" % (a, min(b, 20)): sum(1 for s in segs if a <= s["duration"] < b) for a, b in bins}
    rep["segment_duration_pct"] = pct([s["duration"] for s in segs])
    kept = [feats[c["uid"]] for c in cands if c["decision"] == "keep"]
    rep["quality_kept"] = {k: pct([f.get(k) for f in kept]) for k in ("snr_db", "speech_ratio", "mod_ratio", "flatness", "rms_db")}
    rep["quality_all_read"] = {k: pct([feats[c["uid"]].get(k) for c in cands]) for k in ("snr_db", "speech_ratio")}
    rep["protected"] = dict(files=len(prot), by_set=dict(collections.Counter(p["source"] for p in prot)),
                            read_status=dict(collections.Counter(feats[p["uid"]]["status"] for p in prot)),
                            drops=dict(collections.Counter(c["reason"] for c in cands if c["reason"] in
                                                           ("chemin_protege", "doublon_exact_protege", "quasi_doublon_protege"))))
    th = rep["splits"]["train"]["hours"]
    hps = cfg["report"]["hours_per_step"]
    rep["passes_per_steps"] = {str(n): round(n * hps / th, 2) if th else None for n in cfg["report"]["steps"]}
    rep["not_applied"] = {
        "identification_langue": "non appliquee : aucun detecteur hors ligne fiable pour le fongbe ; toutes les sources sont declarees en fongbe",
        "conversion_format": "aucune conversion : les fichiers non 16 kHz mono 16 bits sont exclus avec la raison conversion_requise",
        "quasi_doublons": "recherches seulement entre fichiers de meme nombre d'echantillons (correlation des enveloppes d'energie)",
        "musique_bruit": "signales par drapeaux (spectre_bruit, modulation_faible, snr_faible), non exclus par defaut",
    }
    return rep


def write_md(path, rep):
    t = rep["totals"]
    title = "# Corpus SSL FonW2V %s" % rep["version"]
    if rep["sample"]:
        title += " (essai : %d fichiers par source)" % rep["sample"]
    L = [title, "", "Cree le %s en %d s. Transcriptions jamais lues ; sources en lecture seule." % (rep["created_utc"], rep["elapsed_s"]), "",
         "## Avant et apres nettoyage", "",
         "| Source | Licence | Fichiers | h declarees | h lues | Fichiers gardes | h segments | Segments |", "|---|---|---|---|---|---|---|---|"]
    for n, p in rep["sources"].items():
        L.append("| %s | %s | %d | %.2f | %.2f | %d | %.2f | %d |" % (n, p["licence"], p["files"], p["declared_h"], p["read_h"], p["kept_files"], p["segment_h"], p["segments"]))
    L.append("| **Total** | | %d | %.2f | %.2f | %d | %.2f | %d |" % (t["files"], t["declared_h"], t["read_h"], t["kept_files"], t["segment_h"], t["segments"]))
    L += ["", "Lignes et exclusions a la lecture des CSV : " + json.dumps(rep["source_rows"], ensure_ascii=False), "",
          "Filtres anterieurs : " + "; ".join("%s : %s" % (n, p["upstream_filter"]) for n, p in rep["sources"].items() if p["upstream_filter"]), "",
          "## Fichiers exclus", "", "| Source | Raison | Fichiers | h |", "|---|---|---|---|"]
    for n, p in rep["sources"].items():
        for r, k in sorted(p["drops"].items(), key=lambda kv: -kv[1]):
            L.append("| %s | %s | %d | %.2f |" % (n, r, k, p["drop_h"].get(r, 0.0)))
    L += ["", "## Drapeaux sur les fichiers gardes (non exclus)", "", "| Source | Drapeaux |", "|---|---|"]
    for n, p in rep["sources"].items():
        L.append("| %s | %s |" % (n, ", ".join("%s %d" % kv for kv in sorted(p["flags"].items())) or "aucun"))
    L += ["", "## Repartition (par locuteur, ou par livre pour la lecture religieuse)", "", "| Split | h | Segments | Groupes | Par source (h) |", "|---|---|---|---|---|"]
    if rep["config"]["split"].get("force_groups"):
        L[-2:-2] = ["Groupes forces : " + json.dumps(rep["config"]["split"]["force_groups"], ensure_ascii=False), ""]
    for k, v in rep["splits"].items():
        L.append("| %s | %.2f | %d | %d | %s |" % (k, v["hours"], v["segments"], v["groups"], ", ".join("%s %.2f" % kv for kv in sorted(v["by_source"].items()))))
    L += ["", "## Segments", "", "Histogramme : " + json.dumps(rep["segment_duration_hist"], ensure_ascii=False),
          "", "Percentiles (s) : " + json.dumps(rep["segment_duration_pct"]), "",
          "## Qualite des fichiers gardes", "", "| Mesure | Percentiles |", "|---|---|"]
    for k, v in rep["quality_kept"].items():
        L.append("| %s | %s |" % (k, json.dumps(v)))
    p = rep["protected"]
    L += ["", "## Benchmarks proteges", "", "Fichiers : %d %s ; lecture %s ; exclusions de candidats : %s" % (
        p["files"], json.dumps(p["by_set"]), json.dumps(p["read_status"]), json.dumps(p["drops"]) if p["drops"] else "aucune"),
        "", "## Passages sur le corpus d'entrainement (%.2f h par pas)" % rep["config"]["report"]["hours_per_step"], "",
        "| Pas | Passages |", "|---|---|"]
    for k, v in rep["passes_per_steps"].items():
        L.append("| %s | %s |" % (k, v))
    L += ["", "## Non applique", ""] + ["- %s : %s" % kv for kv in rep["not_applied"].items()]
    with open(path, "x", encoding="utf-8") as handle:
        handle.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--sample", type=int, default=0, help="nombre de fichiers tires par source (essai)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=4000)
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    out = cfg["output_dir"] + ("_sample%d" % args.sample if args.sample else "")
    if os.path.exists(os.path.join(out, "done")):
        raise SystemExit("DEJA_FAIT " + out)
    existing = [f for f in OUTPUTS if os.path.exists(os.path.join(out, f))]
    if existing:
        raise SystemExit("sorties deja presentes, aucun ecrasement : " + ",".join(existing))
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cands, src_stats, val_spk = sources.load_candidates(cfg)
    prot = sources.load_protected(cfg)
    uids = [c["uid"] for c in cands] + [p["uid"] for p in prot]
    if len(set(uids)) != len(uids):
        raise SystemExit("identifiants en double")
    if args.sample:
        rng = random.Random(cfg["seed"])
        by = collections.defaultdict(list)
        for c in cands:
            by[c["source"]].append(c)
        cands = [c for s in by for c in rng.sample(by[s], min(args.sample, len(by[s])))]
    log("candidats", len(cands), "proteges", len(prot), "locuteurs_validation", len(val_spk))
    items = sorted(("p", p["uid"], p["path"]) for p in prot) + sorted(("c", c["uid"], c["path"]) for c in cands)
    feats, envs = analyze_all(cfg, items, os.path.join(out, "work"), args.workers or cfg["workers"], args.shard_size)
    decide_files(cfg, cands, prot, feats, envs)
    segs, groups = build_segments(cfg, cands, feats)
    log("segments", len(segs), "groupes", len(groups))
    for k in cfg["split"]["ratios"]:
        manifest.write_tsv(os.path.join(out, k + ".tsv"), sorted((s for s in segs if s["split"] == k), key=lambda s: s["segment_id"]))
    manifest.write_parquet(os.path.join(out, "segments.parquet"), segs)
    rows = []
    for c in cands:
        f = feats[c["uid"]]
        r = {k: c.get(k) for k in ("uid", "source", "id", "path", "speaker_id", "group", "licence", "declared_duration",
                                   "decision", "reason", "dup_of", "split", "kept_s", "n_segments")}
        r.update({"f_" + k: f.get(k) for k in FEAT_KEYS})
        rows.append(r)
    manifest.write_parquet(os.path.join(out, "files.parquet"), rows)
    rep = make_report(cfg, args, cands, prot, feats, segs, src_stats, val_spk, time.time() - t0)
    with open(os.path.join(out, "report.json"), "x", encoding="utf-8") as handle:
        json.dump(rep, handle, indent=1, ensure_ascii=False)
    write_md(os.path.join(out, "report.md"), rep)
    open(os.path.join(out, "done"), "x").close()
    log("TOTAUX", json.dumps(rep["totals"]))
    log("SPLITS", json.dumps({k: (v["hours"], v["groups"]) for k, v in rep["splits"].items()}))
    log("FIN", out)


if __name__ == "__main__":
    main()
