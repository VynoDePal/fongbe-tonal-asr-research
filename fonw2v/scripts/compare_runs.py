#!/usr/bin/env python3
"""Compare deux metrics.jsonl pas a pas (controle de reprise : memes donnees, pertes proches)."""
import json
import sys


def load(p):
    return {r["step"]: r for r in (json.loads(line) for line in open(p, encoding="utf-8")) if "loss_total" in r}


a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
if not common:
    raise SystemExit("aucun pas commun")


def rel(k, s):
    return abs(a[s][k] - b[s][k]) / max(abs(a[s][k]), 1e-12)


data_eq = all(abs(a[s]["data_sig"] - b[s]["data_sig"]) <= 1e-9 * max(1.0, abs(a[s]["data_sig"])) for s in common)
res = dict(pas_communs=[common[0], common[-1]], nombre=len(common), donnees_identiques=data_eq,
           num_updates_identiques=all(a[s]["num_updates"] == b[s]["num_updates"] for s in common),
           premier_pas_ecart_rel_loss=rel("loss_total", common[0]),
           max_ecart_rel_loss=max(rel("loss_total", s) for s in common),
           max_ecart_rel_contrastive=max(rel("contrastive", s) for s in common),
           max_ecart_rel_grad_norm=max(rel("grad_norm", s) for s in common),
           dernier_pas_loss=[a[common[-1]]["loss_total"], b[common[-1]]["loss_total"]])
print(json.dumps(res))
ok = data_eq and res["num_updates_identiques"] and res["premier_pas_ecart_rel_loss"] < 1e-3 and res["max_ecart_rel_loss"] < 0.02
print("REPRISE_OK" if ok else "REPRISE_A_VERIFIER")
