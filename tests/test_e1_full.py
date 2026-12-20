"""Full E1 checks (no GPU or cache needed). python -m unittest discover -s tests -p test_e1_full.py -v"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, save_json
from src.e1_full_check import check_config, prepare
from src.e1_full_report import collect


class TestE1Full(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "E1_random_official_s1_full"
        self.d.mkdir()
        self.c = load_config("configs/E1_full.yaml")

    def test_settings(self):
        check_config(self.c)
        self.assertEqual(self.c["lr"], .0006)
        self.assertEqual(self.c["label_smoothing"], .1)
        self.assertEqual(self.c["batch_size"], 32)
        for change in [dict(eval_sets=["val", "test"]), dict(use_boundary=True), dict(init="lrw_video"),
                       dict(distill={"alpha": 0.5}), dict(subset_frac=0.2)]:
            with self.assertRaises(SystemExit):
                check_config(dict(self.c, **change))

    @patch("src.e1_full_check.revision", return_value="test")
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
        for name in ("last.pt", "best.pt"):
            (d / name).touch()
        ck = dict(epoch=2, best_epoch=1, run_id=d.name)
        best = dict(epoch=1, run_id=d.name)
        with patch.dict(sys.modules, torch=Mock(load=Mock(side_effect=[ck, best, ck, best]))):
            prepare(paths, self.c, d)
            (d / "train_log.csv").write_text("epoch\n1\n2\n3\n")
            with self.assertRaisesRegex(SystemExit, "checkpoint/log mismatch"):
                prepare(paths, self.c, d)
        with self.assertRaisesRegex(SystemExit, "settings changed"):
            prepare(paths, dict(self.c, lr=1.e-4), d)
        (d.parent / "index.csv").write_text("cache B")
        with self.assertRaisesRegex(SystemExit, "cache index"):
            prepare(paths, self.c, d)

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
