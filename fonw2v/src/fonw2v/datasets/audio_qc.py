"""Controle qualite audio pour le corpus SSL FonW2V.

Dependances : numpy et le module standard wave. Les fichiers sources sont seulement lus.
Les trames de 20 ms (320 echantillons a 16 kHz) correspondent au pas des representations du modele.
"""
from __future__ import annotations

import hashlib
import math
import wave

import numpy as np

from .segment import plan_segments

SR = 16000
FRAME = 320
FPS = SR / FRAME


class AudioFormatError(Exception):
    """Format PCM non pris en charge."""


def read_pcm(path):
    with wave.open(path, "rb") as handle:
        info = dict(sr=handle.getframerate(), channels=handle.getnchannels(),
                    sampwidth=handle.getsampwidth(), num_samples=handle.getnframes())
        data = handle.readframes(info["num_samples"])
    return data, info


def to_mono_float(data, channels, sampwidth):
    if sampwidth != 2:
        raise AudioFormatError(f"sampwidth {sampwidth}")
    x = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(axis=1)
    return x


def frame_db(x, frame=FRAME):
    m = len(x) // frame
    if m == 0:
        return np.zeros(0, dtype=np.float32)
    f = x[: m * frame].reshape(m, frame).astype(np.float64)
    return (10.0 * np.log10((f * f).mean(axis=1) + 1e-10)).astype(np.float32)


def runs(mask):
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return []
    idx = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    starts = np.concatenate(([0], idx))
    ends = np.concatenate((idx, [len(mask)]))
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(starts, ends)]


def fill_gaps(mask, max_gap):
    out = np.array(mask, dtype=bool, copy=True)
    r = runs(mask)
    for k, (a, b, v) in enumerate(r):
        if not v and 0 < k < len(r) - 1 and b - a <= max_gap:
            out[a:b] = True
    return out


def remove_short(mask, min_len):
    out = np.array(mask, dtype=bool, copy=True)
    for a, b, v in runs(mask):
        if v and b - a < min_len:
            out[a:b] = False
    return out


def max_internal_silence(mask):
    best = 0
    r = runs(mask)
    for k, (a, b, v) in enumerate(r):
        if not v and 0 < k < len(r) - 1:
            best = max(best, b - a)
    return best


def vad(e_db, min_margin_db=6.0, rel_margin=0.3, max_gap_frames=10, min_speech_frames=3):
    """Seuil adaptatif : plancher (p10) + max(marge fixe, part de la dynamique p99 - p10)."""
    if len(e_db) == 0:
        return np.zeros(0, dtype=bool), dict(floor_db=-100.0, p99_db=-100.0, thr_db=-100.0)
    floor = float(np.percentile(e_db, 10))
    p99 = float(np.percentile(e_db, 99))
    thr = floor + max(min_margin_db, rel_margin * (p99 - floor))
    mask = e_db > thr
    mask = fill_gaps(mask, max_gap_frames)
    mask = remove_short(mask, min_speech_frames)
    return mask, dict(floor_db=floor, p99_db=p99, thr_db=thr)


def modulation_ratio(e_db, floor_db, fps=FPS):
    """Part de la modulation d'energie entre 2 et 8 Hz (debit syllabique) dans la bande 0,5-20 Hz."""
    if len(e_db) < 2 * fps:
        return float("nan")
    v = np.maximum(e_db, floor_db).astype(np.float64)
    v = v - v.mean()
    p = np.abs(np.fft.rfft(v * np.hanning(len(v)))) ** 2
    f = np.fft.rfftfreq(len(v), d=1.0 / fps)
    tot = p[(f >= 0.5) & (f <= 20.0)].sum()
    if tot <= 0:
        return float("nan")
    return float(p[(f >= 2.0) & (f <= 8.0)].sum() / tot)


def spectral_flatness(x, mask, frame=FRAME, max_frames=200, nfft=512):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return float("nan")
    if len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).astype(int)]
    f = x[: len(mask) * frame].reshape(len(mask), frame)[idx].astype(np.float64) * np.hanning(frame)
    p = np.abs(np.fft.rfft(f, n=nfft, axis=1)) ** 2 + 1e-12
    return float(np.median(np.exp(np.log(p).mean(axis=1)) / p.mean(axis=1)))


def decide(feat, qc):
    flags = []
    if feat["snr_db"] < qc["low_snr_db"]:
        flags.append("snr_faible")
    if not math.isnan(feat["flatness"]) and feat["flatness"] > qc["noise_flatness"]:
        flags.append("spectre_bruit")
    if not math.isnan(feat["mod_ratio"]) and feat["mod_ratio"] < qc["low_modulation"]:
        flags.append("modulation_faible")
    if feat["clip_ratio"] > qc["clipping_ratio"]:
        flags.append("saturation")
    if abs(feat["dc"]) > qc.get("dc_offset", 0.05):
        flags.append("composante_continue")
    if feat["duration"] < qc["min_clip_sec"]:
        return "drop", "trop_court", flags
    if feat["peak_abs_db"] < qc["silent_peak_db"]:
        return "drop", "silencieux", flags
    if feat["speech_ratio"] < qc["min_speech_ratio"]:
        return "drop", "silence_excessif", flags
    for name in flags:
        if name in qc.get("drop_flags", []):
            return "drop", "drapeau_" + name, flags
    return "keep", "", flags


def analyze(path, cfg, protected=False):
    """Retourne (caracteristiques, enveloppe float16 ou None)."""
    feat = dict(path=path)
    try:
        data, info = read_pcm(path)
    except Exception as exc:  # fichier absent, tronque ou non WAV
        feat.update(status="erreur_lecture", error=f"{type(exc).__name__}: {exc}"[:200])
        return feat, None
    feat.update(info)
    feat["sha1"] = hashlib.sha1(data).hexdigest()
    feat["duration"] = info["num_samples"] / info["sr"] if info["sr"] else 0.0
    if info["num_samples"] == 0 or len(data) < info["num_samples"] * info["channels"] * info["sampwidth"]:
        feat["status"] = "vide_ou_tronque"
        return feat, None
    try:
        x = to_mono_float(data, info["channels"], info["sampwidth"])
    except AudioFormatError as exc:
        feat.update(status="format_non_supporte", error=str(exc))
        return feat, None
    if info["sr"] != SR or info["channels"] != 1:
        feat["status"] = "conversion_requise"
        return feat, None
    e = frame_db(x)
    feat["status"] = "ok"
    if protected:
        return feat, e.astype(np.float16)
    mask, lv = vad(e, **cfg["vad"])
    feat.update(lv)
    feat["peak_abs_db"] = float(20.0 * np.log10(float(np.abs(x).max()) + 1e-10))
    feat["rms_db"] = float(10.0 * np.log10(float((x.astype(np.float64) ** 2).mean()) + 1e-10))
    feat["dc"] = float(x.mean())
    feat["clip_ratio"] = float((np.abs(x) >= 0.999).mean())
    feat["snr_db"] = lv["p99_db"] - lv["floor_db"]
    feat["speech_ratio"] = float(mask.mean()) if len(mask) else 0.0
    feat["speech_s"] = float(mask.sum() / FPS)
    sp = np.flatnonzero(mask)
    feat["lead_silence_s"] = float(sp[0] / FPS) if len(sp) else feat["duration"]
    feat["trail_silence_s"] = float((len(mask) - 1 - sp[-1]) / FPS) if len(sp) else feat["duration"]
    feat["max_internal_silence_s"] = float(max_internal_silence(mask) / FPS)
    feat["mod_ratio"] = modulation_ratio(e, lv["floor_db"])
    feat["flatness"] = spectral_flatness(x, mask)
    decision, reason, flags = decide(feat, cfg["qc"])
    segs = plan_segments(info["num_samples"], mask, e, cfg["segment"]) if decision == "keep" else []
    if decision == "keep" and not segs:
        decision, reason = "drop", "segment_trop_court"
    feat.update(decision=decision, reason=reason, flags=",".join(flags), segments=[[int(a), int(b)] for a, b in segs])
    return feat, e.astype(np.float16)
