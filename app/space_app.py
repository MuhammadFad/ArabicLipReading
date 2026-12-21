"""Hugging Face Spaces entry point (CPU-compatible, ZeroGPU-aware).

Set these Space variables/secrets (never hardcode credentials):
  SHAFAH_DEVELOPMENT_MODE=false
  SHAFAH_ENABLE_SIMULATED_INFERENCE=false   (or true for demo-only mode)
  SHAFAH_HF_MODEL_REPO=<org>/<arabic-lip-reading-models>
  HF_TOKEN=<secret, only if model repo is private>
  SHAFAH_SHAPE_PREDICTOR=/path/to/shape_predictor_68_face_landmarks.dat
  SHAFAH_MEAN_FACE=/path/to/mean_face_landmarks.txt
"""
import os

os.environ.setdefault("SHAFAH_SERVER_NAME", "0.0.0.0")
os.environ.setdefault("SHAFAH_SERVER_PORT", os.environ.get("PORT", "7860"))

from app.app import main

if __name__ == "__main__":
    main()
