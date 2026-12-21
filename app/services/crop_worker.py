"""Mouth-crop worker, run as a separate process by app.services.preprocessing.extract_mouth_crops.

    python -X utf8 -m app.services.crop_worker <video> <out.npz> <shape_predictor> <mean_face>

Why a separate process: in the project env, PyTorch (pip wheel, Intel OpenMP libiomp5md) and the conda
numpy/scikit-image/dlib stack (LLVM OpenMP libomp) cannot share one process on Windows: whichever loads second
fails ("OMP: Error #15" or WinError 127 on fbgemm.dll). This worker never imports torch. It runs exactly the
cropper used to build the training data (src.mouth_crop.MouthCropper) and writes
crops uint8 [N,96,96], n_detected, n_frames, fps to <out.npz>. Exit code 2 + message on stderr on failure.
"""
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 5:
        print("usage: crop_worker <video> <out.npz> <shape_predictor> <mean_face>", file=sys.stderr)
        return 1
    video, out, predictor, mean_face = sys.argv[1:]
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import cv2
    import numpy as np

    from src.mouth_crop import MouthCropper

    cap = cv2.VideoCapture(video)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    try:
        cropper = MouthCropper(predictor_path=predictor, mean_face_path=mean_face)
        crops, _landmarks, n_det, n_frames = cropper.process_video(video)
    except RuntimeError as exc:  # "no face detected in any frame", "too few frames (n)", ...
        print(str(exc), file=sys.stderr)
        return 2
    np.savez(out, crops=crops, n_detected=np.int64(n_det), n_frames=np.int64(n_frames), fps=np.float64(fps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
