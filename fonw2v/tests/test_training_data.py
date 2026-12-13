"""Tests des donnees et du planificateur d'entrainement FonW2V (sans torch ni GPU)."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")))

import numpy as np  # noqa: E402

from fonw2v.datasets import split  # noqa: E402
from fonw2v.training import data as D  # noqa: E402
from fonw2v.training.schedule import lr_at  # noqa: E402
from tests.test_datasets import write_wav  # noqa: E402


class TestBatches(unittest.TestCase):
    def setUp(self):
        self.lengths = np.random.default_rng(3).integers(2 * 16000, 20 * 16000, 5000).tolist()

    def test_cover_and_cost(self):
        b = D.make_batches(self.lengths, 90 * 16000, 12, 20 * 16000, 500, np.random.default_rng(0))
        flat = sorted(i for x in b for i in x)
        self.assertEqual(flat, list(range(len(self.lengths))))
        for x in b:
            self.assertLessEqual(len(x), 12)
            if len(x) > 1:
                self.assertLessEqual(len(x) * min(max(self.lengths[i] for i in x), 20 * 16000), 90 * 16000)

    def test_plan(self):
        p = D.epoch_plan(self.lengths, 90 * 16000, 12, 20 * 16000, 500, 42, 0, 2, 8)
        self.assertEqual(len(p) % 16, 0)
        self.assertEqual(p, D.epoch_plan(self.lengths, 90 * 16000, 12, 20 * 16000, 500, 42, 0, 2, 8))
        self.assertNotEqual(p, D.epoch_plan(self.lengths, 90 * 16000, 12, 20 * 16000, 500, 42, 1, 2, 8))

    def test_crop(self):
        xs = [np.arange(n, dtype=np.float32) for n in (100, 80, 120)]
        out = D.crop(xs, 1000, np.random.default_rng(0), deterministic=True)
        self.assertEqual(out.shape, (3, 80))
        self.assertTrue((out[0] == np.arange(80)).all())
        out = D.crop(xs, 50, np.random.default_rng(0))
        self.assertEqual(out.shape, (3, 50))
        self.assertTrue(all(np.all(np.diff(r) == 1) for r in out))

    def test_read_segment(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.wav")
            x = np.linspace(-0.5, 0.5, 16000).astype(np.float32)
            write_wav(p, x)
            y = D.read_segment(p, 1000, 3200)
            self.assertEqual(len(y), 3200)
            self.assertTrue(np.allclose(y, x[1000:4200], atol=1e-4))
            with self.assertRaises(ValueError):
                D.read_segment(p, 15000, 3200)


class TestSchedule(unittest.TestCase):
    def test_lr(self):
        self.assertAlmostEqual(lr_at(0, 1000, 2e-5, 0.05), 2e-5 / 50)
        self.assertAlmostEqual(lr_at(49, 1000, 2e-5, 0.05), 2e-5)
        self.assertLess(lr_at(999, 1000, 2e-5, 0.05), 1e-9)
        self.assertAlmostEqual(lr_at(5000, 1000, 2e-5, 0.05, 0.1), 2e-6)


class TestForcedSplit(unittest.TestCase):
    def test_forced(self):
        groups = {"g%03d" % i: dict(hours=1.0, by_source={"s": 1.0}) for i in range(100)}
        groups["livre:A"] = dict(hours=3.0, by_source={"r": 3.0})
        groups["livre:B"] = dict(hours=4.0, by_source={"r": 4.0})
        r = dict(train=0.95, valid=0.03, holdout=0.02)
        out = split.assign_splits(groups, r, 42, 0.5, forced={"livre:A": "valid"})
        self.assertEqual(out["livre:A"], "valid")
        self.assertEqual(out["livre:B"], "train")
        self.assertEqual(set(out), set(groups))
        with self.assertRaises(ValueError):
            split.assign_splits(groups, r, 42, 0.5, forced={"absent": "valid"})
        with self.assertRaises(ValueError):
            split.assign_splits(groups, r, 42, 0.5, forced={"livre:A": "test"})


if __name__ == "__main__":
    unittest.main()
