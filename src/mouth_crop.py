"""Mouth-ROI extraction for LRW-AR.

A thin, robust wrapper around the helpers of the official LRW-AR repo
(third_party/lrwar/src/utils/transform.py). That repo is NOT edited; deviations from
third_party/lrwar/run_generate_training_data.py are:

  * `mediapipe` is stubbed (the repo imports it at module level but we only use dlib);
  * frames where dlib finds no face give `None` landmarks and are linearly interpolated
    (the repo crashes on them: predictor(gray, None));
  * the video is decoded once and the crop is done on the in-memory frames;
  * annotations are not copied with `cp` (no such command on Windows) - we read them in place.

The crop algorithm itself (5-frame landmark smoothing, similarity warp of the 5 stable points
33,36,39,42,45 onto the mean face, 96x96 patch centred on landmarks 48:68) is identical to
`crop_mouth_region` in the repo.
"""
import importlib.util
import sys
import types
from collections import deque
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1] / "third_party" / "lrwar"
STD_SIZE = (256, 256)
STABLE_IDS = [33, 36, 39, 42, 45]
SMOOTH_WIN = 5


def _load_repo_transform():
    if "mediapipe" not in sys.modules:  # stub, never used
        sys.modules["mediapipe"] = types.ModuleType("mediapipe")
    spec = importlib.util.spec_from_file_location("lrwar_transform", REPO / "src" / "utils" / "transform.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load_repo_transform()


class MouthCropper:
    def __init__(self, predictor_path=None, mean_face_path=None, upsample=1, crop=96):
        import dlib
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(predictor_path or REPO / "data" / "shape_predictor_68_face_landmarks.dat"))
        self.mean_face = np.loadtxt(mean_face_path or REPO / "data" / "mean_face_landmarks.txt")
        self.upsample = upsample
        self.crop = crop

    # ---- landmarks
    def landmarks(self, gray_frames):
        out = []
        for g in gray_frames:
            rect = T.get_max_erea_face(self.detector(g, self.upsample), g)
            if rect is None:
                out.append(None)
                continue
            s = self.predictor(g, rect)
            out.append(np.array([(s.part(i).x, s.part(i).y) for i in range(68)], dtype=np.int64))
        return out

    @staticmethod
    def interpolate(landmarks):
        """Same logic as landmarks_interpolate() in the repo. Returns None if no frame has a face."""
        landmarks = list(landmarks)
        valid = [i for i, l in enumerate(landmarks) if l is not None]
        if not valid:
            return None
        for k in range(1, len(valid)):
            if valid[k] - valid[k - 1] > 1:
                landmarks = T.linear_interpolate(landmarks, valid[k - 1], valid[k])
        landmarks[:valid[0]] = [landmarks[valid[0]]] * valid[0]
        landmarks[valid[-1]:] = [landmarks[valid[-1]]] * (len(landmarks) - valid[-1])
        return landmarks

    # ---- crop (identical algorithm to crop_mouth_region in the repo)
    def crop_sequence(self, gray_frames, landmarks):
        h = w = self.crop // 2
        q_f, q_l, seq = deque(), deque(), []
        trans = None
        n = len(gray_frames)
        for i in range(n):
            q_l.append(landmarks[i])
            q_f.append(gray_frames[i])
            if len(q_f) == SMOOTH_WIN:
                smoothed = np.mean(q_l, axis=0)
                cur_l, cur_f = q_l.popleft(), q_f.popleft()
                trans_frame, trans = T.warp_img(smoothed[STABLE_IDS, :], self.mean_face[STABLE_IDS, :], cur_f, STD_SIZE)
                tl = trans(cur_l)
                seq.append(T.cut_patch(trans_frame, tl[48:68], h, w))
            if i == n - 1:
                while q_f:
                    cur_f = q_f.popleft()
                    trans_frame = T.apply_transform(trans, cur_f, STD_SIZE)
                    tl = trans(q_l.popleft())
                    seq.append(T.cut_patch(trans_frame, tl[48:68], h, w))
        return np.array(seq, dtype=np.uint8)

    def process_video(self, path):
        """-> (crops uint8 [T,96,96], landmarks int [T,68,2], n_detected, n_frames). Raises on failure."""
        cap = cv2.VideoCapture(str(path))
        gray = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            gray.append(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        cap.release()
        n = len(gray)
        if n < SMOOTH_WIN:
            raise RuntimeError(f"too few frames ({n})")
        raw = self.landmarks(gray)
        n_det = sum(l is not None for l in raw)
        lm = self.interpolate(raw)
        if lm is None:
            raise RuntimeError("no face detected in any frame")
        crops = self.crop_sequence(gray, lm)
        if len(crops) != n:
            raise RuntimeError(f"crop count {len(crops)} != frames {n}")
        return crops, np.stack(lm).astype(np.int16), n_det, n
