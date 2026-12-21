"""Custom-video handling: webcam/WebM normalisation to 25 fps MP4, cached-copy matching, change-event wiring."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from app import config
from app.services.video import (
    _ffmpeg_tool,
    inspect_video,
    needs_normalization,
    normalize_video_25fps,
    probe_video_stream,
    same_video_file,
)

FFMPEG = _ffmpeg_tool("ffmpeg")


def _a_val_clip() -> Path | None:
    import json

    if not config.DATASET_EXAMPLES_PATH.is_file():
        return None
    for e in json.loads(config.DATASET_EXAMPLES_PATH.read_text(encoding="utf-8")):
        p = config.REPOSITORY_DIR / e["video_path"]
        if p.is_file():
            return p
    return None


@unittest.skipUnless(FFMPEG and _a_val_clip(), "ffmpeg or a local LRW-AR validation clip is missing")
class WebcamNormalisationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.clip = _a_val_clip()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_clean_25fps_mp4_is_used_as_is(self) -> None:
        self.assertFalse(needs_normalization(self.clip))

    def test_webm_is_converted_to_constant_25fps_mp4(self) -> None:
        webm = self.tmp / "rec.webm"  # a browser-style WebM (AV1 here: this ffmpeg build has no VP8/VP9 encoder), 30 fps
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(self.clip), "-r", "30", "-c:v", "libsvtav1",
                        "-b:v", "1M", str(webm)], check=True)
        self.assertTrue(needs_normalization(webm))
        out = normalize_video_25fps(webm, self.tmp)
        info = probe_video_stream(out)
        self.assertAlmostEqual(info["avg_frame_rate"], 25.0, places=2)
        self.assertAlmostEqual(info["r_frame_rate"], 25.0, places=2)
        self.assertFalse(needs_normalization(out))
        meta = inspect_video(out, max_size_bytes=config.MAX_VIDEO_SIZE_BYTES, max_duration_seconds=15)
        self.assertAlmostEqual(meta["duration_seconds"], 1.24, delta=0.1)

    def test_cached_and_muted_copies_match_the_registered_file(self) -> None:
        a = self.tmp / "a"; a.mkdir()
        b = self.tmp / "b"; b.mkdir()
        shutil.copy(self.clip, a / "x.mp4")
        shutil.copy(self.clip, b / "x.mp4")
        (b / "muted_x.mp4").write_bytes(b"different bytes")
        (b / "y.mp4").write_bytes((a / "x.mp4").read_bytes())
        self.assertTrue(same_video_file(a / "x.mp4", b / "x.mp4"))
        self.assertTrue(same_video_file(a / "x.mp4", b / "muted_x.mp4"))
        self.assertFalse(same_video_file(a / "x.mp4", b / "y.mp4"))


class ChangeEventWiringTest(unittest.TestCase):
    def test_custom_video_uses_change_event(self) -> None:
        # `input` does not fire for webcam recordings / trims; the handler must be bound to `change`.
        src = (config.APP_DIR / "components" / "lip_reader.py").read_text(encoding="utf-8")
        self.assertIn("custom_video.change(", src)
        self.assertNotIn("custom_video.input(", src)


if __name__ == "__main__":
    unittest.main()
