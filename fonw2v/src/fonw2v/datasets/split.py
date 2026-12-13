"""Repartition train/valid/holdout par groupe (locuteur ou livre), stratifiee par source principale."""
from __future__ import annotations

import random
import zlib


def assign_splits(groups, ratios, seed, max_group_frac, forced=None):
    """groups : {id: {"hours": h, "by_source": {source: h}}} -> {id: split}.

    Un groupe va entier dans un seul split. Un groupe plus gros que max_group_frac de la cible
    d'un petit split reste dans train.
    """
    forced = dict(forced or {})
    missing = sorted(g for g in forced if g not in groups)
    if missing:
        raise ValueError("groupes forces absents : " + ", ".join(missing))
    unknown = sorted(s for s in forced.values() if s not in ratios)
    if unknown:
        raise ValueError("splits forces inconnus : " + ", ".join(unknown))
    free = {g: v for g, v in groups.items() if g not in forced}
    primary = {g: max(v["by_source"].items(), key=lambda kv: (kv[1], kv[0]))[0] for g, v in free.items()}
    small = [k for k in ratios if k != "train"]
    out = {}
    for src in sorted(set(primary.values())):
        gids = sorted(g for g in free if primary[g] == src)
        random.Random(seed + zlib.crc32(src.encode("utf-8"))).shuffle(gids)
        tot = sum(groups[g]["hours"] for g in gids)
        tgt = {k: ratios[k] * tot for k in small}
        cur = {k: 0.0 for k in small}
        for g in gids:
            h = groups[g]["hours"]
            dest = "train"
            for k in small:
                if cur[k] < tgt[k] and h <= max_group_frac * tgt[k] and cur[k] + h <= 1.15 * tgt[k]:
                    dest = k
                    break
            out[g] = dest
            if dest != "train":
                cur[dest] += h
    out.update(forced)
    return out
