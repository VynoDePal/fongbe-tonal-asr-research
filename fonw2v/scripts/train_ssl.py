#!/usr/bin/env python3
"""FonW2V : poursuite du preentrainement SSL wav2vec 2.0 de omniASR_W2V_300M en DDP (strategie A).

Objectif : Wav2Vec2Model.forward de fairseq2 0.6 inchange (contrastive + diversite + penalite des caracteristiques).
Un processus par GPU (torchrun), BF16 autocast, checkpointing des activations par couche, accumulation sans
synchronisation sauf au dernier micro-lot, gradients normalises par le nombre total de cibles (comme fairseq).
Lancement : torchrun --standalone --nproc_per_node 2 scripts/train_ssl.py --config ... --out ...
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "src")))
# Allocateur CUDA par segments extensibles (moins de fragmentation) ; doit etre defini avant l'import de torch.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import yaml  # noqa: E402
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: E402

from fonw2v.training import data as D  # noqa: E402
from fonw2v.training import model as M  # noqa: E402
from fonw2v.training.schedule import lr_at  # noqa: E402

warnings.filterwarnings("ignore", message=".*TypedStorage is deprecated.*")

SR = 16000
G, V = 2, 320
NAMES = ("n", "agg", "ctr", "div", "pen", "corr", "cnt", "masked", "slots", "code_ppl", "prob_ppl", "micro",
         "crop_s", "raw_s", "data_sig")
VERSION = "fonw2v-train-ssl-0.1"


class SslForward(torch.nn.Module):
    """Enveloppe minimale : DDP ne recoit que des tenseurs et des nombres."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, diversity_weight, features_penalty_weight):
        from fairseq2.nn import BatchLayout
        lay = BatchLayout(tuple(x.shape), [x.shape[1]] * x.shape[0], device=x.device)
        return self.model(x, lay, diversity_weight=diversity_weight, features_penalty_weight=features_penalty_weight)


class BatchSet(torch.utils.data.Dataset):
    def __init__(self, rows, batches, ids, seed, epoch, max_crop, normalize, deterministic, tags=None):
        self.rows, self.batches, self.ids, self.seed, self.epoch = rows, batches, ids, seed, epoch
        self.max_crop, self.normalize, self.deterministic, self.tags = max_crop, normalize, deterministic, tags

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, k):
        xs = [D.read_segment(self.rows[i]["audio_path"], self.rows[i]["start_sample"], self.rows[i]["num_samples"])
              for i in self.batches[k]]
        if self.normalize:
            xs = [D.normalize(x) for x in xs]
        rng = np.random.default_rng([self.seed, self.epoch, self.ids[k]])
        x = D.crop(xs, self.max_crop, rng, self.deterministic)
        return torch.from_numpy(x), sum(len(a) for a in xs) / SR, (self.tags[k] if self.tags else "")


def f64(v, dev):
    if torch.is_tensor(v):
        return v.detach().to(torch.float64).reshape(())
    return torch.tensor(float(v), dtype=torch.float64, device=dev)


def micro_stats(loss, out, x, raw_s):
    lg = out.logits.detach()
    dev = lg.device
    mx = lg.argmax(-1) == 0
    mn = lg.argmin(-1) == 0
    q = out.quantizer_output
    vals = [out.num_targets, loss.aggregate, loss.contrastive, loss.diversity, loss.features_penalty, (mx & ~mn).sum(),
            mx.numel(), torch.isinf(lg[..., 1:]).sum(), lg[..., 1:].numel(), q.code_perplexity, q.prob_perplexity, 1,
            x.shape[0] * x.shape[1] / SR, raw_s, x.double().sum()]
    vec = torch.stack([f64(v, dev) for v in vals])
    codes = q.cb.detach().view(-1, G, V).argmax(-1)
    hist = torch.stack([torch.bincount(codes[:, g], minlength=V) for g in range(G)]).float()
    return vec, hist


def summarize(m):
    n = max(m["n"], 1.0)
    return dict(loss_total=m["agg"] / n, contrastive=m["ctr"] / n, diversity=m["div"] / n, features_penalty=m["pen"] / n,
                acc_contrastive=m["corr"] / max(m["cnt"], 1.0), distractors_masked_frac=m["masked"] / max(m["slots"], 1.0),
                code_ppl=m["code_ppl"] / max(m["micro"], 1.0), prob_ppl=m["prob_ppl"] / max(m["micro"], 1.0),
                targets=int(m["n"]))


def codebook_usage(hist):
    h = hist.double().cpu().numpy()
    ppl, top = 0.0, 0.0
    for g in range(G):
        s = h[g].sum()
        if s <= 0:
            continue
        p = h[g][h[g] > 0] / s
        ppl += float(np.exp(-(p * np.log(p)).sum()))
        top = max(top, float(h[g].max() / s))
    act = int((h > 0).sum())
    return dict(codes_actifs=act, codes_actifs_pct=round(100.0 * act / (G * V), 2), codes_inutilises=G * V - act,
                usage_ppl=round(ppl, 2), code_le_plus_frequent_frac=round(top, 4))


def tofloat(v):
    try:
        return float(v)
    except ValueError:
        return None


def gpu_stats():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,temperature.gpu,power.draw,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return [dict(zip(("gpu", "util_pct_instantane", "temp_c", "power_w", "mem_mib"), [tofloat(v) for v in line.split(",")]))
                for line in o.strip().splitlines()]
    except Exception as exc:
        return [dict(erreur=type(exc).__name__)]


def ram_stats():
    d = {}
    with open("/proc/meminfo") as h:
        for line in h:
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0])
    return dict(total_go=round(d["MemTotal"] / 2 ** 20, 2), disponible_go=round(d["MemAvailable"] / 2 ** 20, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args()
    with open(a.config, encoding="utf-8") as h:
        cfg = yaml.safe_load(h)
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    R, O, DC, L, AN = cfg["regime"], cfg["optim"], cfg["data"], cfg["loss"], cfg.get("anomalies", {})
    max_steps = a.max_steps or R["max_steps"]
    accum, planned, seed = R["grad_accum"], R["planned_steps"], cfg["seed"]

    def log(*x):
        if rank == 0:
            print(time.strftime("%H:%M:%S"), *x, flush=True)

    if os.path.exists(os.path.join(a.out, "metrics.jsonl")) or os.path.exists(os.path.join(a.out, "done")):
        log("SORTIE_EXISTE", a.out)
        dist.destroy_process_group()
        sys.exit(1)
    dist.barrier()
    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
    dist.barrier()
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    state = None
    if a.resume:
        want = open(a.resume + ".sha256").read().split()[0]
        if M.sha256_file(a.resume) != want:
            raise SystemExit("empreinte de reprise invalide : " + a.resume)
        state = torch.load(a.resume, map_location="cpu", weights_only=True)
        if state["world"] != world:
            raise SystemExit("nombre de GPU different de la sauvegarde")
    model, info = M.build_model(cfg["model"], state_dict=state["model"] if state else None, fresh=state is None)
    log("MODELE", json.dumps(info, ensure_ascii=False))
    log("ALLOCATEUR", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""))
    if cfg["model"].get("activation_checkpointing", True):
        M.enable_activation_checkpointing(model)
    model.to(dev).train()
    ddp = DDP(SslForward(model), device_ids=[local], broadcast_buffers=True, gradient_as_bucket_view=True,
              find_unused_parameters=cfg["model"].get("find_unused_parameters", False))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=O["lr"], betas=tuple(O["betas"]), eps=O["eps"], weight_decay=O["weight_decay"])
    total_mem = torch.cuda.get_device_properties(dev).total_memory

    rows = D.load_rows(os.path.join(DC["corpus"], "train.tsv"))
    lengths = [r["num_samples"] for r in rows]
    train_h = sum(lengths) / SR / 3600
    max_bs, max_crop = int(DC["max_batch_sec"] * SR), int(DC["max_crop_sec"] * SR)

    def plan(ep):
        return D.epoch_plan(lengths, max_bs, DC["max_batch_items"], max_crop, DC["bucket_chunk"], seed, ep, world, accum)

    p0 = plan(0)
    crop_audio = sum(len(b) * min(min(lengths[i] for i in b), max_crop) for b in p0) / SR
    log("DONNEES", json.dumps(dict(train_h=round(train_h, 2), segments=len(rows), lots_epoque=len(p0),
                                    pas_par_epoque=len(p0) // (world * accum), audio_moyen_lot_s=round(crop_audio / len(p0), 1),
                                    heures_par_pas=round(crop_audio / len(p0) * world * accum / 3600, 3),
                                    perte_recadrage_pct=round(100 * (1 - crop_audio / (sum(lengths[i] for b in p0 for i in b) / SR)), 2))))

    def stream(epoch, pos):
        while True:
            pl = plan(epoch)
            ids = list(range(rank, len(pl), world))
            mine = [pl[i] for i in ids]
            ds = BatchSet(rows, mine[pos:], ids[pos:], seed, epoch, max_crop, DC["normalize_audio"], False)
            nw = DC["num_workers"]
            dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=nw, pin_memory=True,
                                             prefetch_factor=4 if nw else None)
            for k, (x, raw, _) in enumerate(dl):
                yield epoch, pos + k + 1, x, float(raw)
            epoch, pos = epoch + 1, 0

    vrows = D.load_rows(os.path.join(DC["corpus"], "valid.tsv"))
    vrng = np.random.default_rng(seed + 7)
    items = []
    for g in ("general", "religieux"):
        idx = [i for i, r in enumerate(vrows) if (r["source"] == "zindi_religious") == (g == "religieux")]
        k = min(DC["val_" + g + "_segments"], len(idx))
        pick = sorted(vrng.choice(idx, size=k, replace=False).tolist()) if k else []
        bs = D.make_batches([vrows[i]["num_samples"] for i in pick], max_bs, DC["max_batch_items"], max_crop, 10 ** 9,
                            np.random.default_rng(seed + 11))
        items += [(g, [pick[j] for j in b]) for b in bs]
    vmine = items[rank::world]
    log("VALIDATION_FIXE", json.dumps({g: sum(len(b) for t, b in items if t == g) for g in ("general", "religieux")}))

    def evaluate():
        model.eval()
        cs, gs = torch.get_rng_state(), torch.cuda.get_rng_state(dev)
        torch.manual_seed(seed + 1000 + rank)
        ds = BatchSet(vrows, [b for _, b in vmine], list(range(len(vmine))), seed, 0, max_crop, DC["normalize_audio"], True,
                      tags=[g for g, _ in vmine])
        dl = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=2, pin_memory=True)
        acc = {g: torch.zeros(len(NAMES), dtype=torch.float64, device=dev) for g in ("general", "religieux")}
        with torch.no_grad():
            for x, raw, g in dl:
                x = x.to(dev, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, out = ddp.module(x, L["diversity_weight"], L["features_penalty_weight"])
                v, _ = micro_stats(loss, out, x, float(raw))
                acc[g] += v
        for g in acc:
            dist.all_reduce(acc[g])
        torch.set_rng_state(cs)
        torch.cuda.set_rng_state(gs, dev)
        model.train()
        return {g: summarize(dict(zip(NAMES, acc[g].tolist()))) for g in acc}

    def rng_now():
        st = np.random.get_state()
        return dict(py=random.getstate(), np=[st[0], st[1].tolist(), int(st[2]), int(st[3]), float(st[4])],
                    cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(dev))

    def save(step, epoch, pos, extra):
        allrng = [None] * world
        dist.all_gather_object(allrng, rng_now())
        if rank == 0:
            free = shutil.disk_usage(a.out).free / 2 ** 30
            if free < R.get("min_free_gb", 8):
                log("ANOMALIE disque_insuffisant sauvegarde_sautee libre_go %.1f" % free)
            else:
                d = os.path.join(a.out, "ckpt_step%06d" % step)
                tmp = d + ".tmp"
                os.makedirs(tmp)
                sd = {k.replace("_checkpoint_wrapped_module.", ""): v for k, v in model.state_dict().items()}
                sp = os.path.join(tmp, "state.pt")
                torch.save(dict(model=sd, optimizer=opt.state_dict(), step=step, epoch=epoch, micro_pos=pos, rng=allrng,
                                config=cfg, metrics=extra, version=VERSION, world=world), sp)
                hh = M.sha256_file(sp)
                with open(sp + ".sha256", "w") as f:
                    f.write(hh + "  state.pt\n")
                with open(os.path.join(tmp, "metrics.json"), "w") as f:
                    json.dump(extra, f, indent=1)
                os.replace(tmp, d)
                ck = sorted(x for x in os.listdir(a.out) if x.startswith("ckpt_step") and not x.endswith(".tmp"))
                keep = set(ck[-R.get("keep_last", 2):]) | {"ckpt_step%06d" % s for s in R.get("keep_steps", [])}
                for x in ck:
                    if x not in keep:
                        shutil.rmtree(os.path.join(a.out, x))
                log("CHECKPOINT", d, "sha256", hh[:16], "taille_go %.2f" % (os.path.getsize(os.path.join(d, "state.pt")) / 2 ** 30))
        dist.barrier()

    start_step, epoch, pos, cum_audio, skipped = 0, 0, 0, 0.0, 0
    if state:
        opt.load_state_dict(state["optimizer"])
        start_step, epoch, pos = state["step"], state["epoch"], state["micro_pos"]
        cum_audio, skipped = state["metrics"]["cum_audio_s"], state["metrics"]["skipped"]
        r = state["rng"][rank]
        random.setstate((r["py"][0], tuple(r["py"][1]), r["py"][2]))
        np.random.set_state((r["np"][0], np.array(r["np"][1], dtype=np.uint32), r["np"][2], r["np"][3], r["np"][4]))
        torch.set_rng_state(r["cpu"])
        torch.cuda.set_rng_state(r["cuda"], dev)
        log("REPRISE", a.resume, "pas", start_step, "epoque", epoch, "micro_lot", pos)
        del state
    mf = open(os.path.join(a.out, "metrics.jsonl"), "a", encoding="utf-8") if rank == 0 else None

    def write(rec):
        if mf:
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()

    if not a.no_validate and R.get("validate_at_start") and start_step == 0:
        v = evaluate()
        write(dict(step=0, validation=v))
        log("VALIDATION pas 0", json.dumps(v))
    check = dict(grads_ok=None, non_finis=0)
    gen = stream(epoch, pos)
    hist_win = torch.zeros(G, V, device=dev)
    gn_hist, val_hist, bad = [], [], 0
    for step in range(start_step, max_steps):
        lr = lr_at(step, planned, O["lr"], O["warmup_frac"], O.get("min_lr_ratio", 0.0))
        for g in opt.param_groups:
            g["lr"] = lr
        torch.cuda.reset_peak_memory_stats(dev)
        t0, t_data = time.time(), 0.0
        vec = torch.zeros(len(NAMES), dtype=torch.float64, device=dev)
        for mi in range(accum):
            td = time.time()
            epoch, pos, x, raw = next(gen)
            t_data += time.time() - td
            x = x.to(dev, non_blocking=True)
            ctx = ddp.no_sync() if mi < accum - 1 else contextlib.nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, out = ddp(x, L["diversity_weight"], L["features_penalty_weight"])
                loss.aggregate.backward()
            v, hh = micro_stats(loss, out, x, raw)
            vec += v
            hist_win += hh
            del loss, out, x
        dist.all_reduce(vec)
        m = dict(zip(NAMES, vec.tolist()))
        grads = [p.grad for p in params if p.grad is not None]
        torch._foreach_mul_(grads, world / max(m["n"], 1.0))
        if a.check and step == start_step:
            named = list(model.named_parameters())
            none = [n for n, p in named if p.requires_grad and p.grad is None]
            zero = [n for n, p in named if p.grad is not None and float(p.grad.abs().max()) == 0.0]
            nonf = [n for n, p in named if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
            check["grads_ok"] = not (none or zero or nonf)
            log("CHECK_GRADIENTS", json.dumps(dict(parametres=len(named), sans_gradient=len(none), gradient_nul=len(zero),
                                                     non_fini=len(nonf), exemples=(none + zero + nonf)[:10])))
        gn = float(torch.nn.utils.clip_grad_norm_(params, O["clip_norm"]))
        finite = math.isfinite(gn) and math.isfinite(m["agg"])
        log_now = (step + 1) % R["log_every"] == 0 or step == start_step or step + 1 == max_steps
        unorm = None
        if finite:
            snap = [p.detach().clone() for p in params] if log_now else None
            opt.step()
            if snap is not None:
                unorm = math.sqrt(sum(float((p.detach() - s).double().pow(2).sum()) for p, s in zip(params, snap)))
                del snap
            bad = 0
        else:
            bad += 1
            skipped += 1
            check["non_finis"] += 1
        opt.zero_grad(set_to_none=True)
        dt = time.time() - t0
        cum_audio += m["crop_s"]
        mem = torch.tensor([torch.cuda.max_memory_allocated(dev), torch.cuda.max_memory_reserved(dev)], dtype=torch.float64, device=dev)
        allm = [torch.zeros_like(mem) for _ in range(world)]
        dist.all_gather(allm, mem)
        rec = dict(step=step + 1, epoch=epoch, lr=lr, **summarize(m), temperature=M.current_temperature(model.quantizer),
                   num_updates=int(model.quantizer.num_updates), grad_norm=gn, clipped=gn > O["clip_norm"], update_norm=unorm,
                   step_time_s=round(dt, 3), data_wait_s=round(t_data, 3), audio_s=round(m["crop_s"], 2),
                   crop_loss_pct=round(100 * (1 - m["crop_s"] / max(m["raw_s"], 1e-9)), 2),
                   throughput_audio_s_per_s=round(m["crop_s"] / dt, 1), cum_audio_h=round(cum_audio / 3600, 4),
                   passes=round(cum_audio / 3600 / train_h, 5), data_sig=m["data_sig"], skipped=skipped,
                   mem_alloc_go=[round(float(t[0]) / 1e9, 2) for t in allm], mem_reserved_go=[round(float(t[1]) / 1e9, 2) for t in allm])
        an = []
        if not finite:
            an.append("non_fini")
        elif len(gn_hist) >= 10 and gn > AN.get("grad_explosion_factor", 10) * float(np.median(gn_hist[-50:])):
            an.append("gradient_explosif")
        if finite:
            gn_hist.append(gn)
        if max(float(t[1]) for t in allm) > AN.get("mem_saturation_frac", 0.95) * total_mem:
            an.append("memoire_saturee")
        if log_now:
            dist.all_reduce(hist_win)
            rec["codebook"] = codebook_usage(hist_win)
            hist_win.zero_()
            if rank == 0:
                rec["gpu"], rec["ram"] = gpu_stats(), ram_stats()
                if any((s.get("util_pct_instantane") or 100) < AN.get("gpu_underuse_pct", 50) for s in rec["gpu"]):
                    an.append("gpu_sous_utilise_instantane")
            if rec["codebook"]["usage_ppl"] < AN.get("collapse_usage_ppl", 64):
                an.append("quantificateur_effondre")
        if not a.no_validate and ((step + 1) % R["validate_every"] == 0 or step + 1 == max_steps):
            v = evaluate()
            rec["validation"] = v
            val_hist.append(v["general"]["loss_total"])
            if len(val_hist) >= 3 and val_hist[-1] > val_hist[-2] > val_hist[-3]:
                an.append("validation_degradee")
            log("VALIDATION pas %d" % (step + 1), json.dumps(v))
        rec["anomalies"] = an
        write(rec)
        if log_now or an:
            cb = rec.get("codebook", {})
            log("PAS %d loss %.4f ctr %.4f div %.4f pen %.4f acc %.3f masq %.3f ppl %.1f/%.1f usage %s gn %.3f un %s lr %.2e %.1fs %.0f s/s mem %s ep %d%s" % (
                step + 1, rec["loss_total"], rec["contrastive"], rec["diversity"], rec["features_penalty"], rec["acc_contrastive"],
                rec["distractors_masked_frac"], rec["code_ppl"], rec["prob_ppl"], cb.get("usage_ppl", "-"), gn,
                "%.4f" % unorm if unorm is not None else "-", lr, dt, rec["throughput_audio_s_per_s"], rec["mem_alloc_go"], epoch,
                (" ANOMALIES " + ",".join(an)) if an else ""))
        if bad >= 3:
            log("ARRET trois pas non finis consecutifs")
            break
        if not a.no_save and ((step + 1) % R["checkpoint_every"] == 0 or step + 1 == max_steps):
            save(step + 1, epoch, pos, dict(step=step + 1, cum_audio_s=cum_audio, skipped=skipped,
                                            loss_total=rec["loss_total"], validation=rec.get("validation")))
    del gen
    ok = True
    if a.check:
        sig = torch.stack([p.detach().double().sum() for p in params] + [model.quantizer.num_updates.double()])
        alls = [torch.zeros_like(sig) for _ in range(world)]
        dist.all_gather(alls, sig)
        diff = max(float((s - alls[0]).abs().max()) for s in alls)
        ok = bool(check["grads_ok"]) and diff == 0.0 and check["non_finis"] == 0 and bad < 3
        log("CHECK_OK" if ok else "CHECK_KO", json.dumps(dict(gradients=check["grads_ok"], ecart_parametres_entre_gpu=diff,
                                                              pas_non_finis=check["non_finis"], num_updates=int(model.quantizer.num_updates))))
    if mf:
        mf.close()
        if ok and bad < 3:
            open(os.path.join(a.out, "done"), "x").close()
    log("FIN pas", max_steps, "audio_h %.3f" % (cum_audio / 3600))
    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if ok and bad < 3 else 2)


if __name__ == "__main__":
    main()
