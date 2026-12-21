---
title: Shafah · Arabic Lip Reading
emoji: 🗣️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app/space_app.py
pinned: false
---

# Shafah · شفاه

University research demonstration for Arabic word-level visual speech recognition (100 classes).

## Runtime configuration

- **Model weights:** hosted separately on Hugging Face Model Hub (`SHAFAH_HF_MODEL_REPO`).
- **Simulation mode:** controlled via `SHAFAH_DEVELOPMENT_MODE` and `SHAFAH_ENABLE_SIMULATED_INFERENCE`.
- **Landmark assets:** `shape_predictor_68_face_landmarks.dat` and `mean_face_landmarks.txt` are excluded from Git; provide paths via `SHAFAH_SHAPE_PREDICTOR` and `SHAFAH_MEAN_FACE`.
- **ZeroGPU / CPU:** runs on CPU by default and automatically uses CUDA when available.

## Licensing & redistribution notes

- **LRW-AR dataset recordings** must NOT be redistributed in this Space.
- **dlib 68-point shape predictor** (`shape_predictor_68_face_landmarks.dat`) is subject to the iBUG/dlib predictor license terms (non-commercial research unless separately licensed).
- **Third-party code** (`Lipreading_using_Temporal_Convolutional_Networks`, `crns-smartvision/lrwar`) remains excluded from Git and must retain original licenses if bundled in a container.
