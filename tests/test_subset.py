"""python -X utf8 -m unittest tests.test_subset -v

Checks src.data.dataset.stratified_subset: stratified per word, deterministic per seed, train-only.
The real-data test uses the training cache (skipped if it is not built).
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import stratified_subset  # noqa: E402


class TestSubsetSynthetic(unittest.TestCase):
    def setUp(self):
        # 3 words with 100 / 50 / 5 training rows; rows 1000+ are "val/test" and must never be picked
        self.labels = np.array([0] * 100 + [1] * 50 + [2] * 5 + [0, 1, 2] * 10)
        self.train = np.arange(155)

    def test_stratified_equal_counts(self):
        s = stratified_subset(self.train, self.labels, 0.2, seed=0)  # k = round(0.2*155/3) = 10
        c = np.bincount(self.labels[s], minlength=3)
        self.assertEqual(c.tolist(), [10, 10, 5])  # word 2 has only 5 -> all of them

    def test_at_least_one_per_word(self):
        s = stratified_subset(self.train, self.labels, 0.001, seed=0)
        self.assertEqual(np.bincount(self.labels[s], minlength=3).tolist(), [1, 1, 1])

    def test_deterministic_and_seed_dependent(self):
        a = stratified_subset(self.train, self.labels, 0.2, seed=0)
        b = stratified_subset(self.train, self.labels, 0.2, seed=0)
        c = stratified_subset(self.train, self.labels, 0.2, seed=1)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

    def test_only_train_rows(self):
        s = stratified_subset(self.train, self.labels, 0.5, seed=3)
        self.assertTrue(np.isin(s, self.train).all())
        self.assertEqual(len(np.unique(s)), len(s))  # no duplicates

    def test_frac_one_is_identity(self):
        np.testing.assert_array_equal(stratified_subset(self.train, self.labels, 1.0), self.train)


class TestSubsetRealCache(unittest.TestCase):
    def test_official_split(self):
        from src.common import load_paths
        paths = load_paths()
        if not (paths["cache_root"] / "index.csv").exists():
            self.skipTest("training cache not built")
        from src.data.dataset import split_indices
        sp, labels, _, _ = split_indices(paths, "official", "video")
        s = stratified_subset(sp["train"], labels, 0.2, seed=0)
        c = np.bincount(labels[s], minlength=100)
        self.assertTrue(np.isin(s, sp["train"]).all())
        self.assertFalse(np.isin(s, sp["val"]).any())
        self.assertFalse(np.isin(s, sp["test"]).any())
        self.assertGreaterEqual(c.min(), 10)
        self.assertEqual(c.min(), c.max())  # every word has >= k training clips -> exactly equal
        np.testing.assert_array_equal(s, stratified_subset(sp["train"], labels, 0.2, seed=0))


if __name__ == "__main__":
    unittest.main()
