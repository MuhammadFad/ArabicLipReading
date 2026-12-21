"""Central application identity, development, and media-upload settings."""
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPOSITORY_DIR = APP_DIR.parent
STYLESHEET_PATH = APP_DIR / "assets" / "styles.css"
MODEL_REGISTRY_PATH = APP_DIR / "data" / "models.json"
VOCABULARY_PATH = APP_DIR / "data" / "vocabulary.json"
RESEARCH_RESULTS_PATH = APP_DIR / "data" / "research_results.json"

# External / optional runtime assets (never bundled into Git).
ARABIC_CHECKPOINTS_DIR = Path(
    os.environ.get("SHAFAH_MODELS_DIR", str(REPOSITORY_DIR / "checkpoints" / "arabic"))
)
HF_MODEL_REPO = os.environ.get("SHAFAH_HF_MODEL_REPO", "").strip() or None
SHAPE_PREDICTOR_PATH = Path(
    os.environ.get(
        "SHAFAH_SHAPE_PREDICTOR",
        str(REPOSITORY_DIR / "third_party" / "lrwar" / "data" / "shape_predictor_68_face_landmarks.dat"),
    )
)
MEAN_FACE_PATH = Path(
    os.environ.get(
        "SHAFAH_MEAN_FACE",
        str(REPOSITORY_DIR / "third_party" / "lrwar" / "data" / "mean_face_landmarks.txt"),
    )
)

# Preprocessing constants matching training parity (src/data/dataset.py & pilot_C.md).
DEFAULT_FPS = 25.0
WINDOW_FRAMES = 29
MOUTH_SIZE = 96
CROP_SIZE = 88
NORM_MEAN = 0.421
NORM_STD = 0.165
MEAN_WORD_SPAN_SECONDS = (0.329, 0.777)

APP_NAME = "Shafah"
ARABIC_NAME = "شفاه"
SUBTITLE = "Arabic Visual Speech Recognition"


def _environment_flag(name: str, default: bool) -> bool:
    """Read an explicit boolean environment setting or fail on an invalid value."""
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be one of 1/0, true/false, yes/no, or on/off")


def _environment_port(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        port = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer TCP port") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} must be between 1 and 65535")
    return port


DEVELOPMENT_MODE = _environment_flag("SHAFAH_DEVELOPMENT_MODE", True)
SIMULATED_INFERENCE_ENABLED = DEVELOPMENT_MODE and _environment_flag(
    "SHAFAH_ENABLE_SIMULATED_INFERENCE",
    DEVELOPMENT_MODE,
)

SERVER_NAME = os.environ.get("SHAFAH_SERVER_NAME", "127.0.0.1")
SERVER_PORT = _environment_port("SHAFAH_SERVER_PORT", 7860)
SHARE = False

MAX_VIDEO_SIZE_MB = 100
MAX_VIDEO_SIZE_BYTES = MAX_VIDEO_SIZE_MB * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = 15.0
CACHE_CLEANUP_INTERVAL_SECONDS = 600
CACHE_FILE_MAX_AGE_SECONDS = 3600

# Trained checkpoints listed in app/data/models.json (runs/<run>/best.pt) are used unless this is switched off.
USE_REGISTRY_CHECKPOINTS = _environment_flag("SHAFAH_USE_RUN_CHECKPOINTS", True)
# "cpu" / "cuda" to force a device; empty = CUDA when available.
INFERENCE_DEVICE = os.environ.get("SHAFAH_DEVICE", "").strip().lower()
if INFERENCE_DEVICE not in {"", "cpu", "cuda"}:
    raise ValueError("SHAFAH_DEVICE must be cpu, cuda, or empty")

# Dataset demo clips: official VALIDATION clips (never test) listed in app/data/dataset_examples.json, written by
# `python -m app.tools.make_dataset_examples` from the training index (same word start/end the models trained with).
# Only clips whose video exists locally are offered.
DATASET_EXAMPLES_PATH = APP_DIR / "data" / "dataset_examples.json"


def _load_dataset_examples() -> tuple[dict[str, object], ...]:
    import json

    if not DATASET_EXAMPLES_PATH.is_file():
        return ()
    examples = json.loads(DATASET_EXAMPLES_PATH.read_text(encoding="utf-8"))
    out = []
    for ex in examples:
        path = Path(str(ex["video_path"])).expanduser()
        if not path.is_absolute():
            path = REPOSITORY_DIR / path
        if path.is_file():
            out.append(ex)
    return tuple(out)


DATASET_EXAMPLES: tuple[dict[str, object], ...] = _load_dataset_examples()
