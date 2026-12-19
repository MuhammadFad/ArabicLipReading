"""python -X utf8 -m unittest tests.test_losses -v"""
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.losses import ce, distill, kd_kl  # noqa: E402


class TestLosses(unittest.TestCase):
    def test_kd_zero_when_equal(self):
        z = torch.randn(4, 10)
        self.assertLess(float(kd_kl(z, z).abs().max()), 1e-5)

    def test_kd_matches_manual(self):
        s, t, T = torch.randn(3, 5), torch.randn(3, 5), 4.0
        pt, ps = F.softmax(t / T, -1), F.softmax(s / T, -1)
        manual = (pt * (pt.log() - ps.log())).sum(-1) * T * T
        torch.testing.assert_close(kd_kl(s, t, T), manual, rtol=1e-5, atol=1e-6)

    def test_alpha_extremes(self):
        s, t, y = torch.randn(6, 7), torch.randn(6, 7), torch.randint(0, 7, (6,))
        torch.testing.assert_close(distill(s, t, y, alpha=0.0), ce(s, y))
        torch.testing.assert_close(distill(s, t, y, alpha=1.0), kd_kl(s, t).mean())
        # mask=0 everywhere -> plain CE
        torch.testing.assert_close(distill(s, t, y, alpha=0.5, mask=torch.zeros(6)), ce(s, y))


if __name__ == "__main__":
    unittest.main()
