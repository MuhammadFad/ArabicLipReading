"""Parity of the app's model input with training / evaluation, and a real-checkpoint smoke test.

The smoke tests run only where the trained checkpoints (runs/<run>/best.pt), the logged VALIDATION predictions and
the LRW-AR validation videos exist locally; elsewhere they are skipped. Nothing here touches the test split.
"""
import csv
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np

from app import config
from app.services.inference import (
    _check_run_config,
    _run_config,
    run_real_inference,
    timing_to_window,
)
from app.services.model_registry import load_model_registry
from app.services.preprocessing import grid_boundary, plan_model_input
from src.data.windowing import window_frames

REGISTRY = load_model_registry(config.MODEL_REGISTRY_PATH)


def _eval_boundary(k, start, end):
    """src/data/build_eval_windows.boundary, copied (that module imports src.common at load)."""
    t_mid = (np.asarray(k) + 0.5) / 25.0
    b = ((t_mid >= start) & (t_mid < end)).astype(np.uint8)
    if b.sum() == 0:
        b[np.argmin(np.abs(t_mid - 0.5 * (start + end)))] = 1
    return b


class InputPlanParityTests(unittest.TestCase):
    def test_with_timestamps_equals_training_window(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(500):
            fps = float(rng.choice([25.0, 29.97, 30.0, 23.976]))
            n_src = int(rng.integers(20, 40))
            dur = n_src / fps
            start = float(rng.uniform(0, dur * 0.8))
            end = float(min(dur, start + rng.uniform(0.02, 0.9)))
            if end <= start:
                continue
            plan = plan_model_input(n_src, fps, start_time=start, end_time=end)
            k, src, _valid, b = window_frames(n_src, fps, start, end)
            np.testing.assert_array_equal(plan["k"], k)
            np.testing.assert_array_equal(plan["src"], src)
            np.testing.assert_array_equal(plan["boundary"], b.astype(np.float32))
            self.assertEqual(plan["protocol"], "with_timestamps")

    def test_no_timestamps_equals_full_clip_eval_window(self) -> None:
        span = config.MEAN_WORD_SPAN_SECONDS
        for fps in (25.0, 29.97, 30.0, 23.976):
            for n_src in range(27, 40):
                dur = n_src / fps
                T = int(round(dur * 25))
                if not 1 <= T <= 32:
                    continue
                plan = plan_model_input(n_src, fps)
                k = np.arange(T)
                src = np.clip(np.floor((k + 0.5) / 25.0 * fps).astype(np.int64), 0, n_src - 1)
                np.testing.assert_array_equal(plan["src"], src)
                np.testing.assert_array_equal(plan["boundary"], _eval_boundary(k, *span).astype(np.float32))
                self.assertEqual(plan["protocol"], "no_timestamps")
                self.assertEqual(plan["protocol_evaluated"], 29 <= T <= 32)

    def test_long_clip_without_timestamps_is_flagged(self) -> None:
        plan = plan_model_input(250, 25.0)  # 10 s
        self.assertEqual(len(plan["k"]), 29)
        self.assertEqual(plan["protocol"], "no_timestamps_clip_centre")
        self.assertFalse(plan["protocol_evaluated"])
        self.assertGreater(float(plan["boundary"].sum()), 0)
        np.testing.assert_array_equal(grid_boundary(np.arange(3), 5.0, 5.01), np.array([0, 0, 1], np.float32))

    def test_only_trusted_timing_is_used_as_timestamps(self) -> None:
        self.assertEqual(timing_to_window(None), (None, None))
        self.assertEqual(timing_to_window({"start_time": 0.1, "end_time": 1.1, "timing_source": "automatic"}),
                         (None, None))
        self.assertEqual(timing_to_window({"start_time": 0.2, "end_time": 0.6, "timing_source": "manual"}), (0.2, 0.6))
        self.assertEqual(timing_to_window({"start_time": 0.2, "end_time": 0.6, "timing_source": "annotated"}),
                         (0.2, 0.6))

    def test_registry_matches_each_run_config(self) -> None:
        checked = 0
        for mid, m in REGISTRY.items():
            ref = config.REPOSITORY_DIR / m["checkpoint_reference"]
            cfg = _run_config(ref)
            if cfg is None:
                continue
            _check_run_config(mid, m["family"], m["requires_boundary_input"], cfg)
            if m["family"] == "dctcn":
                self.assertEqual(cfg["split"], "official")
            checked += 1
        if checked == 0:
            self.skipTest("no run folders present")


def _val_clip_paths():
    ex_file = config.DATASET_EXAMPLES_PATH
    if not ex_file.is_file():
        return []
    out = []
    for e in json.loads(ex_file.read_text(encoding="utf-8")):
        p = config.REPOSITORY_DIR / e["video_path"]
        if p.is_file() and e["split"] == "official_val":
            out.append((p, e))
    return out


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch not installed")
class RealCheckpointSmokeTests(unittest.TestCase):
    """E5b on two validation clips, both protocols, against the logged val predictions (fp16 GPU eval)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.clips = _val_clip_paths()[:2]
        cls.run_dir = config.REPOSITORY_DIR / REGISTRY["E5b"]["run_dir"]
        if not cls.clips or not (cls.run_dir / "best.pt").is_file():
            raise unittest.SkipTest("validation videos or E5b checkpoint not available locally")

    def _logged(self, condition: str, cache_index: int) -> np.ndarray | None:
        f = self.run_dir / f"eval_val_best_{condition}_dryrun" / "predictions.npz"
        if not f.is_file():
            return None
        z = np.load(f)
        hit = np.flatnonzero(z["idx"] == cache_index)  # idx = cache rows (src/eval_test.py write_outputs)
        if not len(hit):
            return None
        lg = z["logits"][hit[0]].astype(np.float64)
        p = np.exp(lg - lg.max())
        return p / p.sum()

    def test_e5b_both_protocols_match_logged_validation_predictions(self) -> None:
        for path, ex in self.clips:
            for condition, timing in (
                ("with_timestamps", {"start_time": ex["word_start_time"], "end_time": ex["word_end_time"],
                                     "timing_source": "annotated"}),
                ("no_timestamps", {"start_time": 0.1, "end_time": 1.0, "timing_source": "automatic"}),
            ):
                out = run_real_inference(path, "E5b", timing, REGISTRY, create_preview=False)
                self.assertFalse(out["simulated"])
                self.assertEqual(out["protocol"], condition)
                self.assertTrue(out["protocol_evaluated"])
                self.assertEqual(out["checkpoint_run_id"], "E5b_c4_kd_official_s1_full")
                self.assertAlmostEqual(sum(out["probabilities"]), 1.0, places=4)
                expected_T = 29 if condition == "with_timestamps" else int(round(ex["n_src_frames"] / ex["fps"] * 25))
                self.assertEqual(out["frames_used"], expected_T)
                logged = self._logged(condition, ex["cache_index"])
                if logged is not None:
                    self.assertEqual(int(np.argmax(logged)), int(out["top_five"][0]["class_index"]))
                    self.assertLess(float(np.abs(logged - np.array(out["probabilities"])).max()), 0.02)


if __name__ == "__main__":
    unittest.main()
