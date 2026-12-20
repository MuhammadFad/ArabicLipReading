"""Central application identity, development, and media-upload settings."""
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPOSITORY_DIR = APP_DIR.parent
STYLESHEET_PATH = APP_DIR / "assets" / "styles.css"
MODEL_REGISTRY_PATH = APP_DIR / "data" / "models.json"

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

SERVER_NAME = "127.0.0.1"
SERVER_PORT = _environment_port("SHAFAH_SERVER_PORT", 7860)
SHARE = False

MAX_VIDEO_SIZE_MB = 100
MAX_VIDEO_SIZE_BYTES = MAX_VIDEO_SIZE_MB * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = 15.0
CACHE_CLEANUP_INTERVAL_SECONDS = 600
CACHE_FILE_MAX_AGE_SECONDS = 3600

# Add only approved, locally available examples with the required annotation fields.
DATASET_EXAMPLES: tuple[dict[str, object], ...] = ()
