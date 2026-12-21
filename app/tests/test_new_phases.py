"""Automated tests for vocabulary, research dashboard, preprocessing, and inference."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app import config
from app.app import build_app
from app.services.inference import (
    RealInferenceUnavailable,
    _is_english_init_file,
    real_inference_status,
    resolve_checkpoint_path,
    run_real_inference,
)
from app.services.model_registry import load_model_registry
from app.services.preprocessing import (
    build_boundary_vector,
    default_mean_span,
    estimate_word_interval_from_motion,
    normalize_mouth_frames,
    sample_window_indices,
    save_mouth_preview_gif,
)
from app.services.real_comparison import run_real_comparison
from app.services.research import (
    build_bar_chart_svg,
    build_line_chart_svg,
    load_research_bundle,
    metric_series_from_epochs,
    pilot_d_table_rows,
)
from app.services.vocabulary import (
    get_entry_by_arabic,
    get_entry_by_index,
    load_vocabulary,
    search_vocabulary,
)


class VocabularyTests(unittest.TestCase):
    def test_exact_100_words_match_sorted_labels(self) -> None:
        vocab = load_vocabulary()
        self.assertEqual(len(vocab), 100)
        self.assertEqual([e["class_index"] for e in vocab], list(range(100)))

        labels_path = config.REPOSITORY_DIR / "LRW-AR" / "LRW-AR" / "sorted_labels.txt"
        if labels_path.is_file():
            expected = [
                line.strip()
                for line in labels_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual([e["arabic"] for e in vocab], expected)

    def test_search_and_lookup_helpers(self) -> None:
        entry = get_entry_by_index(24)
        self.assertEqual(entry["arabic"], "السلام")
        self.assertEqual(get_entry_by_arabic("السلام"), entry)

        self.assertTrue(any(e["arabic"] == "السلام" for e in search_vocabulary("peace")))
        self.assertTrue(any(e["arabic"] == "إن" for e in search_vocabulary("ان")))
        self.assertTrue(any(e["class_index"] == 14 for e in search_vocabulary("14")))
        self.assertEqual(len(search_vocabulary("")), 100)


class ResearchDashboardTests(unittest.TestCase):
    def test_loads_genuine_reports_without_fabricating_future_results(self) -> None:
        bundle = load_research_bundle()
        self.assertGreaterEqual(len(bundle["pilot_d_runs"]), 5)
        self.assertGreaterEqual(len(bundle["pilot_d_epochs"]), 40)
        self.assertGreaterEqual(len(bundle["pilot_c_epochs"]), 40)

        # Generated from logged files by app.tools.import_results; never hand-typed.
        manifest = bundle["manifest"]
        self.assertGreaterEqual(len(manifest.get("full_training_results")), 8)
        self.assertGreaterEqual(len(manifest.get("test_evaluations")), 16)
        self.assertEqual(len(manifest.get("cross_validation_results")), 1)
        self.assertTrue(all(t["forced"] is False for t in manifest["test_evaluations"]))

        rows = pilot_d_table_rows(bundle["pilot_d_runs"])
        self.assertEqual(len(rows), len(bundle["pilot_d_runs"]))

        series = metric_series_from_epochs(bundle["pilot_d_epochs"], "val_top1")
        svg = build_line_chart_svg("Pilot D Val Top-1", series)
        self.assertIn("<svg", svg)
        self.assertIn("pilotD1_ref", svg)

        bar_svg = build_bar_chart_svg("Test", [("A", 90.0, "ep 9")])
        self.assertIn("90.00%", bar_svg)


class PreprocessingTests(unittest.TestCase):
    def test_normalization_matches_training_parity(self) -> None:
        crops = np.full((29, 96, 96), 128, dtype=np.uint8)
        out = normalize_mouth_frames(crops)
        self.assertEqual(out.shape, (29, 88, 88))
        self.assertEqual(out.dtype, np.float32)
        expected = (128.0 / 255.0 - 0.421) / 0.165
        self.assertAlmostEqual(float(out.mean()), expected, places=5)

    def test_window_sampling_and_non_zero_boundary(self) -> None:
        idx, _k0 = sample_window_indices(n_frames=25, start_time=0.2, end_time=0.6, fps=25.0)
        self.assertEqual(len(idx), 29)
        self.assertGreaterEqual(int(idx.min()), 0)
        self.assertLessEqual(int(idx.max()), 24)

        bvec = build_boundary_vector(0.2, 0.6, idx, fps=25.0)
        self.assertEqual(bvec.shape, (29,))
        self.assertGreater(float(bvec.sum()), 0.0)

        # Very short word still marks at least one frame.
        short_bvec = build_boundary_vector(0.500, 0.501, np.arange(29), fps=25.0)
        self.assertEqual(float(short_bvec.sum()), 1.0)

    def test_interval_estimation_and_preview_gif(self) -> None:
        lo, hi = default_mean_span(2.0)
        self.assertLess(lo, hi)

        flat = np.zeros((30, 32, 32), dtype=np.uint8)
        s, e = estimate_word_interval_from_motion(flat, fps=25.0)
        self.assertLess(s, e)

        with tempfile.TemporaryDirectory() as tmp:
            out_gif = Path(tmp) / "preview.gif"
            crops = np.random.randint(0, 255, (5, 48, 48), dtype=np.uint8)
            saved = save_mouth_preview_gif(crops, output_path=out_gif, fps=25.0, scale=2)
            self.assertTrue(saved.is_file())
            self.assertGreater(saved.stat().st_size, 0)


class RealInferenceSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = load_model_registry(config.MODEL_REGISTRY_PATH)

    def test_english_init_weights_rejected_as_arabic_classifiers(self) -> None:
        self.assertTrue(_is_english_init_file(Path("lrw_resnet18_dctcn_video.pth")))
        self.assertTrue(_is_english_init_file(Path("lrw_resnet18_dctcn_video_boundary.pth")))
        self.assertFalse(_is_english_init_file(Path("best.pt")))

    def test_e4_excluded_and_missing_checkpoint_never_falls_back(self) -> None:
        self.assertIsNone(resolve_checkpoint_path("E4"))
        with self.assertRaises(RealInferenceUnavailable):
            run_real_inference("missing.mp4", "E4", None, self.models)

        status = real_inference_status(self.models)
        self.assertEqual(set(status), set(self.models))
        # An explicit checkpoint path that does not exist disables the model; nothing falls back.
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"SHAFAH_CKPT_E3": "missing_checkpoint.pt"}):
            self.assertIsNone(resolve_checkpoint_path("E3"))
            self.assertFalse(real_inference_status(self.models)["E3"]["available"])

        comp = run_real_comparison("missing.mp4", ["E3", "E4"], {"start_time": 0.1, "end_time": 0.6}, self.models)
        self.assertFalse(comp["simulated"])
        self.assertEqual(comp["successes"], [])
        self.assertEqual(len(comp["failures"]), 2)


class AppBuildSmokeTest(unittest.TestCase):
    def test_build_app_assembles_all_four_tabs(self) -> None:
        demo = build_app()
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main()
