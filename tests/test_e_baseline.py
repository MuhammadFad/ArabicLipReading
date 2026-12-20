"""Daou VO checks (no GPU or cache needed). python -m unittest discover -s tests -p test_e_baseline.py -v"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, save_json
from src.e_baseline import check_config, prepare, collate_clips, variable_crop, build_model
from src.models.e_baseline import temporal_mean
from src.e_baseline_report import collect


class TestBaseline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "E_Baseline_official_s1_full"
        self.d.mkdir()
        self.c = load_config("configs/E_Baseline.yaml")

    def test_settings(self):
        check_config(self.c)
        self.assertEqual(self.c["lr"], .0003)
        self.assertEqual(self.c["label_smoothing"], 0.)
        self.assertEqual(self.c["batch_size"], 32)
        for change in [dict(eval_sets=["val", "test"]), dict(use_boundary=True), dict(init="lrw_video"),
                       dict(distill={"alpha": 0.5}), dict(subset_frac=0.2), dict(epochs=10), dict(warmup_epochs=1)]:
            with self.assertRaises(SystemExit):
                check_config(dict(self.c, **change))

    @patch("src.e_baseline.revision", return_value="test")
    @patch("builtins.print")
    def test_resume(self, _print, _revision):
        d = self.d
        paths = dict(cache_root=d.parent, third_party_tcn=d.parent)
        (d.parent / "index.csv").write_text("cache A")
        prepare(paths, self.c, d)
        save_json(dict(config=self.c), d / "config.json")
        (d / "train_log.csv").write_text("epoch\n1\n2\n")
        with self.assertRaisesRegex(SystemExit, "missing last.pt"):
            prepare(paths, self.c, d)
        ck = dict(epoch=2, best_epoch=1, run_id=d.name)
        best = dict(epoch=1, run_id=d.name)
        torch.save(ck, d / "last.pt")
        torch.save(best, d / "best.pt")
        prepare(paths, self.c, d)
        (d / "train_log.csv").write_text("epoch\n1\n2\n3\n")
        with self.assertRaisesRegex(SystemExit, "checkpoint/log mismatch"):
            prepare(paths, self.c, d)
        with self.assertRaisesRegex(SystemExit, "settings changed"):
            prepare(paths, dict(self.c, lr=1.e-4), d)
        (d.parent / "index.csv").write_text("cache B")
        with self.assertRaisesRegex(SystemExit, "cache index"):
            prepare(paths, self.c, d)

    def test_crop_and_pool(self):
        with patch("src.e_baseline.random.randint", side_effect=[8, 20]):
            self.assertEqual(variable_crop(list(range(29)), .4), list(range(8, 20)))
        x, y, lengths = collate_clips([(torch.ones(2, 2, 2), 7), (torch.zeros(4, 2, 2), 8)])
        self.assertEqual(lengths.tolist(), [4, 2])
        self.assertEqual(y.tolist(), [8, 7])
        self.assertEqual(x[1, 2:].sum().item(), 0)
        h = torch.tensor([[[1., 2., 3., 4.]], [[2., 4., 80., 80.]]])
        torch.testing.assert_close(temporal_mean(h, lengths), torch.tensor([[2.5], [3.]]))

    def test_mstcn(self):
        m = build_model(self.c).eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 36066916)
        self.assertEqual(len(m.tcn), 4)
        for block, d in zip(m.tcn, [1, 2, 4, 8]):
            for branches in [block.first, block.second]:
                self.assertEqual([b.conv.kernel_size[0] for b in branches], [3, 5, 7])
                self.assertTrue(all(b.conv.dilation == (d,) for b in branches))
        with torch.no_grad():
            x = torch.randn(1, 5, 88, 88)
            self.assertEqual(m(x).shape, (1, 100))
            with self.assertRaises(ValueError):
                m(x, torch.ones(1, 5))

    def test_best_vs_last(self):
        d = self.d
        data = dict(n_train=14949, n_val=1873, eval_sets=dict(val=1873))
        save_json(dict(run_id=d.name, config=self.c, data=data, model=dict(params=42, loaded_from=None),
                       env=dict(gpu="fixture"), resumed=[]), d / "config.json")
        val = dict(n=1873, ckpt_epoch=9, top1=.4, top5=.8, macro_precision=.3, macro_recall=.4, macro_f1=.33)
        save_json(dict(run_id=d.name, selected="best.pt", best_epoch=9, best_val_top1=.4, results=dict(val=val)),
                  d / "summary.json")
        with open(d / "train_log.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("epoch train_top1 train_loss val_loss val_top1 val_top5 epoch_sec".split())
            for i in range(1, 31):
                w.writerow([i, .2, 3., 2., .4 if i == 9 else .3, .8, 60])
        row, _ = collect(d)
        self.assertEqual((row["best_epoch"], row["final_val_top1"], row["val_top1"]), (9, .3, .4))
        self.assertFalse(row["still_rising_last3"])
        with open(d / "train_log.csv", "a") as f:
            f.write("30,0.2,3,2,0.3,0.8,60\n")
        with self.assertRaisesRegex(SystemExit, "missing or repeated epochs"):
            collect(d)


if __name__ == "__main__":
    unittest.main()
