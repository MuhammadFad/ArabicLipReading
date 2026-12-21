"""Focused tests for media validation, timing, registry, and mock result contracts."""
import math
import struct
import tempfile
import unittest
from pathlib import Path

from app import config
from app.components.comparison_callbacks import render_comparison
from app.services.mock_inference import (
    MockInferenceUnavailable,
    run_mock_inference,
)
from app.services.mock_comparison import run_mock_comparison
from app.services.model_registry import load_model_registry
from app.services.video import (
    VideoValidationError,
    center_interval,
    inspect_video,
    validate_interval,
)


def _iso_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


def _synthetic_mp4() -> bytes:
    file_type = _iso_box(b"ftyp", b"isom\x00\x00\x02\x00isom")
    movie_header = _iso_box(
        b"mvhd",
        b"\x00\x00\x00\x00" + struct.pack(">IIII", 0, 0, 1000, 2500) + bytes(8),
    )
    handler = _iso_box(b"hdlr", bytes(4) + bytes(4) + b"vide\x00")
    description = _iso_box(
        b"stsd",
        bytes(4) + struct.pack(">I", 1) + struct.pack(">I4s", 8, b"avc1"),
    )
    sample_table = _iso_box(b"stbl", description)
    media_information = _iso_box(b"minf", sample_table)
    media = _iso_box(b"mdia", handler + media_information)
    track = _iso_box(b"trak", media)
    movie = _iso_box(b"moov", movie_header + track)
    return file_type + movie + _iso_box(b"mdat", bytes(32))


def _ebml_element(element_id: bytes, payload: bytes) -> bytes:
    if len(payload) >= 127:
        raise ValueError("Test element payload is too large for the one-byte size.")
    return element_id + bytes((0x80 | len(payload),)) + payload


def _synthetic_webm() -> bytes:
    header = _ebml_element(b"\x1a\x45\xdf\xa3", b"")
    scale = _ebml_element(b"\x2a\xd7\xb1", (1_000_000).to_bytes(3, "big"))
    duration = _ebml_element(b"\x44\x89", struct.pack(">d", 2500.0))
    info = _ebml_element(b"\x15\x49\xa9\x66", scale + duration)
    track_type = _ebml_element(b"\x83", b"\x01")
    codec_id = _ebml_element(b"\x86", b"V_VP8")
    track = _ebml_element(b"\xae", track_type + codec_id)
    tracks = _ebml_element(b"\x16\x54\xae\x6b", track)
    segment = _ebml_element(b"\x18\x53\x80\x67", info + tracks)
    return header + segment


class VideoServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_directory = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_directory.name)

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def _write_video(self, name: str, content: bytes) -> Path:
        path = self.directory / name
        path.write_bytes(content)
        return path

    def test_mp4_duration_codec_and_size_are_read_from_content(self) -> None:
        path = self._write_video("clip.mp4", _synthetic_mp4())

        result = inspect_video(
            path,
            max_size_bytes=100_000,
            max_duration_seconds=15,
        )

        self.assertEqual(result["container"], "MP4/MOV")
        self.assertEqual(result["video_codec"], "H.264")
        self.assertAlmostEqual(result["duration_seconds"], 2.5)
        self.assertEqual(result["size_bytes"], path.stat().st_size)

    def test_webm_duration_and_video_codec_are_read(self) -> None:
        path = self._write_video("clip.webm", _synthetic_webm())

        result = inspect_video(
            path,
            max_size_bytes=100_000,
            max_duration_seconds=15,
        )

        self.assertEqual(result["container"], "WebM")
        self.assertEqual(result["video_codec"], "VP8")
        self.assertAlmostEqual(result["duration_seconds"], 2.5)

    def test_invalid_content_size_and_duration_are_rejected(self) -> None:
        invalid_path = self._write_video("notes.txt", b"not a video")
        with self.assertRaises(VideoValidationError):
            inspect_video(
                invalid_path,
                max_size_bytes=100_000,
                max_duration_seconds=15,
            )

        mp4_path = self._write_video("large.mp4", _synthetic_mp4())
        with self.assertRaisesRegex(VideoValidationError, "upload limit"):
            inspect_video(
                mp4_path,
                max_size_bytes=10,
                max_duration_seconds=15,
            )
        with self.assertRaisesRegex(VideoValidationError, "duration limit"):
            inspect_video(
                mp4_path,
                max_size_bytes=100_000,
                max_duration_seconds=2,
            )

    def test_center_timing_and_interval_bounds(self) -> None:
        self.assertEqual(center_interval(3.0), (1.0, 2.0))
        self.assertEqual(center_interval(0.5), (0.0, 0.5))
        validate_interval(0.0, 1.0, 1.0)
        for interval in ((-0.1, 0.5), (0.5, 0.5), (0.5, 1.1)):
            with self.subTest(interval=interval), self.assertRaises(VideoValidationError):
                validate_interval(*interval, 1.0)
        with self.assertRaises(VideoValidationError):
            validate_interval(0, math.inf, 1)


class ModelAndMockServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.models = load_model_registry(config.MODEL_REGISTRY_PATH)

    def test_registry_contains_visual_models_not_audio_teacher(self) -> None:
        self.assertEqual(
            set(self.models),
            {"E_Baseline", "E1", "E2", "E2_C28", "E3", "E3_C4", "E5", "E5b"},
        )
        self.assertNotIn("E4", self.models)
        # Every entry names the trained run it serves (runs/<run>/best.pt).
        for model in self.models.values():
            self.assertTrue(model["real_inference_available"])
            self.assertEqual(model["checkpoint_reference"], f"{model['run_dir']}/best.pt")
        self.assertEqual(self.models["E_Baseline"]["family"], "daou_vo")
        self.assertFalse(self.models["E2"]["requires_boundary_input"])
        self.assertTrue(self.models["E3"]["requires_boundary_input"])
        self.assertTrue(self.models["E5"]["requires_boundary_input"])

    def test_mock_output_is_deterministic_ordered_and_normalized(self) -> None:
        args = (
            "temporary-video-reference",
            "E2",
            {"start_time": 0.0, "end_time": 1.0, "timing_source": "automatic"},
            self.models,
        )
        first = run_mock_inference(*args, enabled=True)
        second = run_mock_inference(*args, enabled=True)

        self.assertEqual(first["top_five"], second["top_five"])
        probabilities = [item["probability"] for item in first["top_five"]]
        self.assertEqual(len(probabilities), 5)
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertEqual(first["predicted_arabic_word"], first["top_five"][0]["arabic_word"])
        self.assertTrue(first["simulated"])
        self.assertIsNone(first["mouth_preview_reference"])

    def test_mock_cannot_run_when_disabled(self) -> None:
        with self.assertRaises(MockInferenceUnavailable):
            run_mock_inference(
                "temporary-video-reference",
                "E2",
                {"start_time": 0.0, "end_time": 1.0, "timing_source": "manual"},
                self.models,
                enabled=False,
            )

    def test_mock_models_have_deterministic_model_specific_rankings(self) -> None:
        timing = {
            "start_time": 0.0,
            "end_time": 1.0,
            "timing_source": "automatic",
        }
        e1_first = run_mock_inference("video", "E1", timing, self.models, enabled=True)
        e1_second = run_mock_inference("video", "E1", timing, self.models, enabled=True)
        e2 = run_mock_inference("video", "E2", timing, self.models, enabled=True)
        e5 = run_mock_inference("video", "E5", timing, self.models, enabled=True)

        self.assertEqual(e1_first["top_five"], e1_second["top_five"])
        self.assertNotEqual(e1_first["top_five"], e2["top_five"])
        self.assertNotEqual(e2["predicted_arabic_word"], e5["predicted_arabic_word"])

    def test_comparison_keeps_successes_when_one_model_fails(self) -> None:
        result = run_mock_comparison(
            "video",
            ["E1", "E4", "E2"],
            {
                "start_time": 0.0,
                "end_time": 1.0,
                "timing_source": "manual",
            },
            self.models,
            enabled=True,
        )

        self.assertEqual([item["model_id"] for item in result["successes"]], ["E1", "E2"])
        self.assertEqual([item["model_id"] for item in result["failures"]], ["E4"])
        self.assertTrue(all(item["simulated"] for item in result["successes"]))
        rendered = render_comparison(result)
        self.assertIn("E4", rendered)
        self.assertIn("SIMULATED UI OUTPUT", rendered)
        self.assertIn("NOT RESEARCH FINDINGS", rendered)


if __name__ == "__main__":
    unittest.main()
