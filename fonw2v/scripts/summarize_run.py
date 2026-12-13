#!/usr/bin/env python3
"""Resume d'un entrainement FonW2V a partir de metrics.jsonl (lecture seule)."""
import json
import sys

recs = [json.loads(line) for line in open(sys.argv[1] + "/metrics.jsonl", encoding="utf-8")]
print("| Pas | Loss | Contrastive | Diversite | Penalite | Precision | Distracteurs masques | Perplexite prob | Usage codes | Codes actifs | Norme grad | Norme maj | s/pas | s audio/s | VRAM alloc |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in recs:
    if "codebook" not in r:
        continue
    c = r["codebook"]
    print("| %d | %.4f | %.4f | %.4f | %.4f | %.3f | %.3f | %.1f | %.1f | %d | %.3f | %s | %.1f | %.0f | %s |" % (
        r["step"], r["loss_total"], r["contrastive"], r["diversity"], r["features_penalty"], r["acc_contrastive"],
        r["distractors_masked_frac"], r["prob_ppl"], c["usage_ppl"], c["codes_actifs"], r["grad_norm"],
        "%.4f" % r["update_norm"] if r.get("update_norm") is not None else "-", r["step_time_s"],
        r["throughput_audio_s_per_s"], r["mem_alloc_go"]))
print()
print("| Pas | Groupe | Loss | Contrastive | Diversite | Precision | Perplexite prob |")
print("|---|---|---|---|---|---|---|")
for r in recs:
    for g, v in (r.get("validation") or {}).items():
        print("| %d | %s | %.4f | %.4f | %.4f | %.3f | %.1f |" % (r["step"], g, v["loss_total"], v["contrastive"], v["diversity"],
                                                             v["acc_contrastive"], v["prob_ppl"]))
an = sorted({x for r in recs for x in r.get("anomalies", [])})
last = [r for r in recs if "loss_total" in r][-1]
print()
print("ANOMALIES", an, "PAS_SAUTES", last["skipped"], "AUDIO_H", last["cum_audio_h"], "PASSAGES", last["passes"],
      "NUM_UPDATES", last["num_updates"], "TEMPERATURE", last["temperature"])
