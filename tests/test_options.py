"""Pilot-D options: label smoothing (incl. with KD), mixup alpha 0, TTA views.
python -X utf8 -m unittest tests.test_options -v"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import mixup_batch  # noqa: E402
from src.evaluate import tta_views  # noqa: E402
from src.losses import ce, distill, kd_kl  # noqa: E402


class TestOptions(unittest.TestCase):
    def test_label_smoothing_ce(self):
        z, y, eps = torch.randn(8, 10), torch.randint(0, 10, (8,)), 0.1
        q = torch.full((8, 10), eps / 10); q[torch.arange(8), y] += 1 - eps
        manual = -(q * F.log_softmax(z, -1)).sum(-1).mean()
        torch.testing.assert_close(ce(z, y, eps), manual)

    def test_label_smoothing_only_on_ce_term_with_kd(self):
        s, t, y, a, T, eps = torch.randn(6, 7), torch.randn(6, 7), torch.randint(0, 7, (6,)), 0.5, 4.0, 0.1
        expect = (1 - a) * ce(s, y, eps) + a * kd_kl(s, t, T).mean()  # KD term unchanged by LS
        torch.testing.assert_close(distill(s, t, y, a, T, label_smoothing=eps), expect)

    def test_mixup_alpha0_is_identity(self):
        x, y, b = torch.randn(4, 3, 5, 5), torch.arange(4), torch.rand(4, 3)
        xm, (ya, yb), bm, (ta, tb), lam = mixup_batch(x, y, b, None, 0.0)
        self.assertIs(xm, x); self.assertIs(bm, b); self.assertEqual(lam, 1.0)
        self.assertTrue(torch.equal(ya, y) and torch.equal(yb, y))
        # loss reduces to plain CE: lam*ce(ya) + (1-lam)*ce(yb) == ce(y)
        z = torch.randn(4, 4)
        torch.testing.assert_close(lam * ce(z, ya) + (1 - lam) * ce(z, yb), ce(z, y))

    def test_tta_views(self):
        x = torch.randn(2, 29, 96, 96)
        self.assertEqual(len(tta_views(x, "none")), 1)
        self.assertTrue(torch.equal(tta_views(x, "none")[0], x[..., 4:92, 4:92]))  # = eval centre crop
        self.assertEqual(len(tta_views(x, "flip")), 2)
        self.assertTrue(torch.equal(tta_views(x, "flip")[1], x[..., 4:92, 4:92].flip(-1)))
        v5 = tta_views(x, "crops5")
        self.assertEqual(len(v5), 5)
        self.assertTrue(all(v.shape == (2, 29, 88, 88) for v in v5))
        self.assertTrue(torch.equal(v5[4], x[..., 8:, 8:]))
        self.assertEqual(len(tta_views(x, "flip_crops5")), 10)

    def test_dataset_center_crop_matches_tta_none(self):
        from src.data.dataset import LRWARDataset
        from src.common import load_paths
        paths = load_paths()
        if not (paths["cache_root"] / "frames.npy").exists():
            self.skipTest("no cache")
        labels = np.zeros(100000, np.int64)
        a = LRWARDataset(paths, [0, 1], labels, "video", False, True)
        b = LRWARDataset(paths, [0, 1], labels, "video", False, True, eval_crop="full")
        xa, xb = a[1][0], b[1][0]
        self.assertEqual(tuple(xb.shape[1:]), (96, 96))
        self.assertTrue(torch.equal(xa, tta_views(xb[None], "none")[0][0]))


if __name__ == "__main__":
    unittest.main()
