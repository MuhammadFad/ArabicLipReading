"""python -X utf8 -m unittest tests.test_windowing -v"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.windowing import window_audio, window_frames  # noqa: E402


class TestWindow(unittest.TestCase):
    def test_25fps_identity_and_centre(self):
        # 30 frames @25 fps, word 0.45-0.69 s -> centre 0.57 s lies in frame floor(14.25)=14 -> window k=0..28
        k, src, valid, b = window_frames(30, 25.0, 0.45, 0.69)
        np.testing.assert_array_equal(k, np.arange(29))
        np.testing.assert_array_equal(src, np.arange(29))  # identity resampling at 25 fps
        self.assertTrue(valid.all())
        exp = np.zeros(29, np.uint8); exp[11:17] = 1  # same as tests/test_boundaries.py hand check
        np.testing.assert_array_equal(b, exp)

    def test_30fps_resampled_by_timestamp(self):
        # 36 frames @30 fps (1.2 s). output frame k centre (k+.5)/25 -> src floor((k+.5)*30/25)
        k, src, valid, b = window_frames(36, 30.0, 0.5, 0.7)  # centre 0.6 -> frame 15 -> k = 1..29
        self.assertEqual(int(k[0]), 1)
        self.assertEqual(int(src[0]), int(np.floor(1.5 * 1.2)))  # = 1
        self.assertEqual(int(src[14]), int(np.floor(15.5 * 1.2)))  # = 18
        self.assertEqual(int(src[-1]), 35)  # k=29: floor(29.5*1.2)=35, the last real frame (36 frames)
        self.assertTrue(valid.all())
        self.assertEqual(int(b.sum()), 5)  # centres 0.50..0.66 s inside [0.5, 0.7): k=12..16

    def test_padding_when_word_near_end(self):
        k, src, valid, b = window_frames(30, 25.0, 1.0, 1.15)  # centre 1.075 -> frame 26 -> k = 12..40
        self.assertEqual(int(k[0]), 12)
        self.assertEqual(int((~valid).sum()), 11)  # k=30..40 beyond the 30-frame clip
        self.assertEqual(int(src[-1]), 29)  # padded with the last real frame

    def test_audio_window(self):
        wav = np.arange(1, 20001, dtype=np.int16)  # sample s has value s+1
        a = window_audio(wav, 1)
        self.assertEqual(len(a), 18560)
        self.assertEqual(int(a[0]), 641)  # starts at sample 640
        b = window_audio(wav, -1)
        self.assertEqual(int(b[639]), 0)  # zero padded before t=0
        self.assertEqual(int(b[640]), 1)  # sample 0
        c = window_audio(wav, 2)  # 1280 + 18560 = 19840 <= 20000 -> no padding at the end
        self.assertEqual(int(c[-1]), 19840)


if __name__ == "__main__":
    unittest.main()
