"""Tests unitaires de la preparation du corpus SSL FonW2V (audio synthetique, aucun fichier reel)."""
import csv
import os
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")))

import numpy as np  # noqa: E402

from fonw2v.datasets import audio_qc, dedup, manifest, segment, sources, split  # noqa: E402

CFG = dict(
    vad=dict(min_margin_db=6.0, rel_margin=0.3, max_gap_frames=10, min_speech_frames=3),
    qc=dict(min_clip_sec=1.0, silent_peak_db=-55.0, min_speech_ratio=0.15, low_snr_db=6.0, noise_flatness=0.5,
            low_modulation=0.15, clipping_ratio=0.001, dc_offset=0.05, drop_flags=[]),
    segment=dict(trim_margin_s=0.3, min_sec=2.0, target_min_sec=3.0, target_max_sec=15.0, max_sec=20.0),
)


def write_wav(path, x, sr=16000, channels=1):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def speechlike(seconds, pad=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * 16000)) / 16000
    body = rng.standard_normal(len(t)) * 0.3 * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2
    sil = rng.standard_normal(int(pad * 16000)) * 1e-4
    return np.concatenate([sil, body, sil]).astype(np.float32)


class TestSources(unittest.TestCase):
    def test_transcription_never_read(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.csv")
            with open(p, "w", encoding="utf-8", newline="") as h:
                w = csv.writer(h)
                w.writerow(["id", "audio_path", "transcription", "speaker_id", "duration", "recommended_validation"])
                w.writerow(["x1", "a/x1.wav", "texte", "S1", "3.0", "0"])
                w.writerow(["x2", "a/x2.wav", "texte", "S2", "4.0", "1"])
                w.writerow(["x3", "a/x3.wav", "texte", "S2", "4.0", "0"])
            rows = list(sources.read_rows(p))
            self.assertTrue(all("transcription" not in r for r in rows))
            cfg = dict(validation_speakers_from=dict(csv=p, column="recommended_validation", equals="1"),
                       sources=[dict(name="s", csv=p, audio_root=d, licence="L", group="speaker_id")])
            cands, stats, vs = sources.load_candidates(cfg)
            self.assertEqual(vs, {"S2"})
            self.assertEqual([c["id"] for c in cands], ["x1"])
            self.assertEqual(stats["s"]["exclu_locuteur_validation"], 2)
            self.assertEqual(cands[0]["path"], os.path.join(d, "a/x1.wav"))


class TestVadSegment(unittest.TestCase):
    def test_vad_bursts(self):
        e = np.full(400, -60.0, dtype=np.float32)
        e[100:200] = -20.0
        e[205:300] = -20.0
        mask, _ = audio_qc.vad(e, **CFG["vad"])
        self.assertTrue(mask[100:300].all())
        self.assertFalse(mask[:100].any() or mask[300:].any())

    def test_trim(self):
        mask = np.zeros(400, dtype=bool)
        mask[100:250] = True
        segs = segment.plan_segments(400 * 320, mask, np.where(mask, -20.0, -60.0), CFG["segment"])
        self.assertEqual(segs, [((100 - 15) * 320, (250 + 15 - 85) * 320)])

    def test_long_split(self):
        m = 3000
        mask = np.ones(m, dtype=bool)
        e = -20.0 + 3 * np.sin(np.arange(m) / 7.0)
        segs = segment.plan_segments(m * 320, mask, e, CFG["segment"])
        self.assertGreater(len(segs), 3)
        pos = 0
        for st, ns in segs:
            self.assertEqual(st, pos)
            self.assertLessEqual(ns / 16000, 20.0)
            self.assertGreaterEqual(ns / 16000, 2.0)
            pos = st + ns
        self.assertEqual(pos, m * 320)

    def test_too_short(self):
        mask = np.zeros(200, dtype=bool)
        mask[50:60] = True
        self.assertEqual(segment.plan_segments(200 * 320, mask, np.zeros(200), CFG["segment"]), [])


class TestDedupSplit(unittest.TestCase):
    def test_near_duplicates(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((5, 100)).astype(np.float32)
        b = np.concatenate([a[2:3] * 2 + 1, rng.standard_normal((3, 100))]).astype(np.float32)
        self.assertEqual([(i, j) for i, j, _ in dedup.near_duplicates_across(a, b, 0.95)], [(2, 0)])
        e = np.concatenate([a, a[1:2]]).astype(np.float32)
        self.assertEqual([(i, j) for i, j, _ in dedup.near_duplicates_within(e, 0.95)], [(1, 5)])
        flat = np.zeros((2, 100), dtype=np.float32)
        self.assertEqual(dedup.near_duplicates_within(flat, 0.95), [])

    def test_split_groups(self):
        groups = {"g%03d" % i: dict(hours=1.0, by_source={"s": 1.0}) for i in range(200)}
        groups["big"] = dict(hours=50.0, by_source={"s": 50.0})
        out = split.assign_splits(groups, dict(train=0.95, valid=0.03, holdout=0.02), 42, 0.5)
        self.assertEqual(set(out), set(groups))
        self.assertEqual(out["big"], "train")
        hv = sum(groups[g]["hours"] for g, s in out.items() if s == "valid")
        hh = sum(groups[g]["hours"] for g, s in out.items() if s == "holdout")
        self.assertTrue(6 <= hv <= 9, hv)
        self.assertTrue(4 <= hh <= 6, hh)
        self.assertEqual(out, split.assign_splits(groups, dict(train=0.95, valid=0.03, holdout=0.02), 42, 0.5))


class TestAnalyze(unittest.TestCase):
    def test_files(self):
        with tempfile.TemporaryDirectory() as d:
            good, silent, stereo, trunc = (os.path.join(d, n) for n in ("g.wav", "s.wav", "st.wav", "t.wav"))
            write_wav(good, speechlike(6.0))
            write_wav(silent, np.zeros(16000 * 4, dtype=np.float32))
            write_wav(stereo, np.zeros(16000 * 4, dtype=np.float32), channels=2)
            write_wav(trunc, speechlike(4.0))
            with open(trunc, "r+b") as h:
                h.truncate(os.path.getsize(trunc) // 2)
            f, env = audio_qc.analyze(good, CFG)
            self.assertEqual((f["status"], f["decision"]), ("ok", "keep"), f)
            self.assertEqual(len(f["segments"]), 1)
            st, ns = f["segments"][0]
            self.assertGreater(st, 0)
            self.assertTrue(5.5 <= ns / 16000 <= 7.0, ns)
            self.assertEqual(len(env), int(8.0 * 16000) // 320)
            f, _ = audio_qc.analyze(silent, CFG)
            self.assertEqual((f["decision"], f["reason"]), ("drop", "silencieux"))
            f, _ = audio_qc.analyze(stereo, CFG)
            self.assertEqual(f["status"], "conversion_requise")
            f, _ = audio_qc.analyze(trunc, CFG)
            self.assertIn(f["status"], ("erreur_lecture", "vide_ou_tronque"))
            f, _ = audio_qc.analyze(os.path.join(d, "absent.wav"), CFG)
            self.assertEqual(f["status"], "erreur_lecture")

    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.tsv")
            row = dict(segment_id="s:x#0", audio_path="/a/b.wav", start_sample=320, num_samples=48000, duration=3.0,
                       source="s", group="g", split="train")
            manifest.write_tsv(p, [row])
            self.assertEqual(list(manifest.read_tsv(p)), [row])
            with self.assertRaises(FileExistsError):
                manifest.write_tsv(p, [row])


if __name__ == "__main__":
    unittest.main()
