"""Central application identity and local development settings."""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPOSITORY_DIR = APP_DIR.parent
STYLESHEET_PATH = APP_DIR / "assets" / "styles.css"

APP_NAME = "Shafah"
ARABIC_NAME = "شفاه"
SUBTITLE = "Arabic Visual Speech Recognition"

DEVELOPMENT_MODE = True
SERVER_NAME = "127.0.0.1"
SERVER_PORT = 7860
SHARE = False
