"""Video preprocessing matching Shafah training/evaluation parity.

Reuses ``src.mouth_crop.MouthCropper`` and ``src.boundaries.boundary_vector``
whenever optional vision dependencies (cv2, dlib) and landmark files exist.
Pure numpy helpers (window sampling, centre cropping, normalization, boundary
vector construction, motion estimation) work with zero heavy dependencies.
"""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from app import config


class PreprocessingUnavailable(RuntimeError):
    """Raised when required video decoding or landmark resources are missing."""


def check_preprocessing_readiness() -> dict[str, Any]:
    """Report which preprocessing dependencies and landmark files are available."""
    has_cv2 = importlib.util.find_spec("cv2") is not None
    has_dlib = importlib.util.find_spec("dlib") is not None
    has_predictor = config.SHAPE_PREDICTOR_PATH.is_file()
    has_mean_face = config.MEAN_FACE_PATH.is_file()
    ready = has_cv2 and has_dlib and has_predictor and has_mean_face
    missing: list[str] = []
    if not has_cv2:
        missing.append("opencv-python (cv2)")
    if not has_dlib:
        missing.append("dlib")
    if not has_predictor:
        missing.append(f"shape predictor ({config.SHAPE_PREDICTOR_PATH.name})")
    if not has_mean_face:
        missing.append(f"mean face landmarks ({config.MEAN_FACE_PATH.name})")
    return {
        "ready": ready,
        "has_cv2": has_cv2,
        "has_dlib": has_dlib,
        "has_predictor": has_predictor,
        "has_mean_face": has_mean_face,
        "missing": missing,
    }


def normalize_mouth_frames(
    crops: np.ndarray,
    *,
    crop_size: int = config.CROP_SIZE,
    mean: float = config.NORM_MEAN,
    std: float = config.NORM_STD,
) -> np.ndarray:
    """Apply exact eval-time parity: scale [0,1], centre-crop 96->88, normalise."""
    if crops.ndim != 3:
        raise ValueError(f"Expected crops of shape [T, H, W], got {crops.shape}")
    arr = crops.astype(np.float32) / 255.0
    h, w = arr.shape[1], arr.shape[2]
    if h >= crop_size and w >= crop_size and (h != crop_size or w != crop_size):
        oy = (h - crop_size) // 2
        ox = (w - crop_size) // 2
        arr = arr[:, oy : oy + crop_size, ox : ox + crop_size]
    elif h != crop_size or w != crop_size:
        raise ValueError(f"Mouth crop size {h}x{w} is smaller than target {crop_size}x{crop_size}")
    return np.ascontiguousarray((arr - mean) / std, dtype=np.float32)


def sample_window_indices(
    n_frames: int,
    start_time: float,
    end_time: float,
    fps: float,
    *,
    window_frames: int = config.WINDOW_FRAMES,
) -> tuple[np.ndarray, int]:
    """Return ``(frame_indices[window_frames], k0)`` centred on the word midpoint.

    Edge-pads by clamping to ``[0, n_frames - 1]`` when the clip is shorter than
    ``window_frames`` or the word lies near the clip edge.
    """
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if end_time <= start_time:
        raise ValueError(f"end_time ({end_time}) must be > start_time ({start_time})")
    mid_frame = int(round(((start_time + end_time) / 2.0) * fps))
    k0 = mid_frame - (window_frames // 2)
    raw = np.arange(k0, k0 + window_frames, dtype=np.int64)
    clamped = np.clip(raw, 0, n_frames - 1)
    return clamped, k0


def build_boundary_vector(
    start_time: float,
    end_time: float,
    frame_indices: np.ndarray,
    fps: float,
) -> np.ndarray:
    """Build per-frame binary boundary vector aligned to ``frame_indices``.

    Matches ``src.boundaries.boundary_vector`` frame-centre convention:
    frame ``i`` covers ``[i/fps, (i+1)/fps)`` and is active iff its centre
    lies inside ``[start_time, end_time)``. Guarantees at least one ``1`` so
    boundary-aware E3/E5 models never receive an all-zero vector.
    """
    if end_time <= start_time:
        raise ValueError(f"end_time ({end_time}) must be > start_time ({start_time})")
    if fps <= 0:
        raise ValueError("fps must be positive")
    idx = np.asarray(frame_indices, dtype=np.float64)
    centres = (idx + 0.5) / fps
    vec = ((centres >= start_time) & (centres < end_time)).astype(np.float32)
    if vec.sum() == 0 and len(vec) > 0:
        mid_time = (start_time + end_time) / 2.0
        nearest = int(np.argmin(np.abs(centres - mid_time)))
        vec[nearest] = 1.0
    return vec


def default_mean_span(duration_seconds: float) -> tuple[float, float]:
    """Return the Pilot C mean-train span clamped to the clip duration."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    lo, hi = config.MEAN_WORD_SPAN_SECONDS
    if duration_seconds <= hi:
        # Scale proportionally inside short clips while keeping a positive span.
        return 0.0, float(duration_seconds)
    return float(lo), float(hi)


def estimate_word_interval_from_motion(
    gray_frames: np.ndarray,
    fps: float,
    *,
    min_duration: float = 0.2,
    max_duration: float = 1.1,
) -> tuple[float, float]:
    """Heuristic visual speech-interval estimator from frame-to-frame motion energy.

    Falls back to a centred interval if motion is flat or frames are too short.
    """
    n = int(gray_frames.shape[0])
    duration = n / fps if fps > 0 else 0.0
    if n < 3 or fps <= 0:
        return default_mean_span(max(duration, 0.1))

    diffs = np.abs(np.diff(gray_frames.astype(np.float32), axis=0)).mean(axis=(1, 2))
    if not np.isfinite(diffs).all() or float(diffs.max() - diffs.min()) < 1e-3:
        half = min(0.5, duration / 2.0)
        centre = duration / 2.0
        return max(0.0, centre - half), min(duration, centre + half)

    threshold = float(diffs.mean() + 0.35 * diffs.std())
    active = np.flatnonzero(diffs >= threshold)
    if len(active) == 0:
        centre = duration / 2.0
        return max(0.0, centre - 0.5), min(duration, centre + 0.5)

    start = float(active[0]) / fps
    end = float(active[-1] + 2) / fps
    end = min(duration, max(end, start + min_duration))
    if end - start > max_duration:
        peak = int(np.argmax(diffs))
        centre = (peak + 0.5) / fps
        start = max(0.0, centre - max_duration / 2.0)
        end = min(duration, start + max_duration)
    return start, end


def save_mouth_preview_gif(
    crops: np.ndarray,
    output_path: Path | None = None,
    *,
    fps: float = config.DEFAULT_FPS,
    scale: int = 2,
) -> Path:
    """Write extracted grayscale mouth crops [T, H, W] uint8 to an animated GIF preview."""
    from PIL import Image

    if crops.ndim != 3 or len(crops) == 0:
        raise ValueError("crops must be a non-empty [T, H, W] array")
    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(prefix="shafah_mouth_", suffix=".gif", delete=False)
        output_path = Path(tmp.name)
        tmp.close()

    frames = []
    for frame in crops:
        img = Image.fromarray(frame.astype(np.uint8), mode="L")
        if scale > 1:
            img = img.resize((img.width * scale, img.height * scale), Image.Resampling.BILINEAR)
        frames.append(img)

    frame_ms = max(20, int(round(1000.0 / max(fps, 1.0))))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_ms,
        loop=0,
    )
    return output_path


def preprocess_video_for_model(
    video_path: str | Path,
    *,
    start_time: float | None = None,
    end_time: float | None = None,
    variable_length: bool = False,
    create_preview: bool = False,
) -> dict[str, Any]:
    """Run full mouth-ROI extraction and parity normalization for a video clip.

    Returns ``video_tensor`` ([T, 88, 88] float32), ``boundary`` ([T] float32),
    ``fps``, ``n_frames``, ``n_detected``, and optional ``mouth_preview_path``.
    """
    status = check_preprocessing_readiness()
    if not status["ready"]:
        raise PreprocessingUnavailable(
            "Real video preprocessing requires: " + ", ".join(status["missing"]) + "."
        )

    import cv2
    from src.mouth_crop import MouthCropper

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or config.DEFAULT_FPS)
    if fps <= 0:
        fps = config.DEFAULT_FPS
    cap.release()

    cropper = MouthCropper(
        predictor_path=config.SHAPE_PREDICTOR_PATH,
        mean_face_path=config.MEAN_FACE_PATH,
    )
    crops, _landmarks, n_det, n_frames = cropper.process_video(path)
    duration = n_frames / fps

    if start_time is None or end_time is None:
        start_time, end_time = estimate_word_interval_from_motion(crops, fps)

    if variable_length:
        indices = np.arange(n_frames, dtype=np.int64)
        selected = crops
    else:
        indices, _k0 = sample_window_indices(
            n_frames,
            start_time,
            end_time,
            fps,
            window_frames=config.WINDOW_FRAMES,
        )
        selected = crops[indices]

    video_tensor = normalize_mouth_frames(selected)
    boundary = build_boundary_vector(start_time, end_time, indices, fps)
    preview_path = save_mouth_preview_gif(selected, fps=fps) if create_preview else None

    return {
        "video_tensor": video_tensor,
        "boundary": boundary,
        "fps": fps,
        "n_frames": n_frames,
        "n_detected": n_det,
        "duration_seconds": duration,
        "start_time": float(start_time),
        "end_time": float(end_time),
        "mouth_preview_path": str(preview_path) if preview_path else None,
    }
