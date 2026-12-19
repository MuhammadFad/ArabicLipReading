"""Run from project root:  python -X utf8 -m unittest tests.test_boundaries -v"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.boundaries import boundary_vector, read_target_times  # noqa: E402


class TestBoundary(unittest.TestCase):
    def test_hand_checked_real_clip(self):
        # clip train/إن/00001045_إن : word "إن" spoken 0.45 s -> 0.69 s, 30 frames @25 fps (0.04 s each).
        # frame centres (i+0.5)*0.04: i=10 -> 0.42 (<0.45, 0)   i=11 -> 0.46 (in, 1)
        #                             i=16 -> 0.66 (in, 1)       i=17 -> 0.70 (>=0.69, 0)
        # => ones exactly at frames 11..16 (6 frames)
        v = boundary_vector(0.45, 0.69, 30)
        expected = np.zeros(30, dtype=np.uint8)
        expected[11:17] = 1
        np.testing.assert_array_equal(v, expected)
        self.assertEqual(v.dtype, np.uint8)

    def test_word_covers_whole_clip(self):
        np.testing.assert_array_equal(boundary_vector(0.0, 1.2, 30), np.ones(30, dtype=np.uint8))

    def test_end_beyond_clip_is_truncated(self):
        v = boundary_vector(1.0, 5.0, 30)  # frame centre 25*... i=25 -> 1.02 is first one
        self.assertEqual(int(v.argmax()), 25)
        self.assertEqual(int(v.sum()), 5)  # frames 25..29

    def test_word_shorter_than_a_frame_still_marked(self):
        # 0.41-0.43 lies strictly inside frame 10 (0.40-0.44) but misses its centre 0.42? (0.42 is inside) ->
        # use 0.425-0.435 which excludes the centre 0.42 and the next centre 0.46
        v = boundary_vector(0.425, 0.435, 30)
        self.assertEqual(int(v.sum()), 1)
        self.assertEqual(int(v.argmax()), 10)  # midpoint 0.43 -> frame int(0.43*25)=10

    def test_bad_interval(self):
        with self.assertRaises(ValueError):
            boundary_vector(0.5, 0.5, 30)

    def test_csv_exactly_once_and_repeated(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_text("conf,end,start,word\n0.69,0.69,0.45,إن\n0.85,0.9,0.69,على\n0.2,1.14,0.9,إن\n", encoding="utf-8")
            self.assertEqual(read_target_times(p, "على"), [(0.69, 0.9)])
            self.assertEqual(len(read_target_times(p, "إن")), 2)  # ambiguous -> skipped by build_all
            self.assertEqual(read_target_times(p, "غير"), [])


if __name__ == "__main__":
    unittest.main()
