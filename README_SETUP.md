# LRW-AR lip-reading: local setup, audit and preprocessing

Windows 11, RTX 4060 Laptop 8 GB, conda env `lrwar` (Python 3.10). Everything below was actually run, in this order.
Run python scripts with `python -X utf8` (Arabic folder names / console output).

## 1. Environment
```powershell
winget install -e --id CondaForge.Miniforge3          # then open "Miniforge Prompt"
conda create -n lrwar python=3.10 -y
conda activate lrwar
conda install -c conda-forge dlib ffmpeg -y
pip install opencv-python numpy pandas scikit-image tqdm scikit-learn ipykernel gradio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install gdown
pip install facenet-pytorch --no-deps                 # --no-deps: it pins torch<2.3 and would downgrade CUDA torch
python -m ipykernel install --user --name lrwar --display-name "Python (lrwar)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Verified: `2.5.1+cu121 True NVIDIA GeForce RTX 4060 Laptop GPU`.
**Important (Windows):** run everything from an activated env (Miniforge Prompt, `conda activate lrwar`). If you call the env's
python.exe directly (e.g. from Git Bash), first put its DLL folders on PATH or sklearn/BLAS crashes with `0xc06d007f`:
```bash
E=/c/Users/LaptopV/miniforge3/envs/lrwar; export PATH="$E:$E/Library/bin:$E/Library/mingw-w64/bin:$E/Scripts:$PATH"
```
Note: `ipykernel install` must be run with the env's python (`conda activate lrwar` first), otherwise it uses another interpreter.

## 2. Third-party code (cloned into `third_party/`, never edited)
```bash
cd third_party
git clone https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks   # Ma et al.
git clone https://github.com/crns-smartvision/lrwar                                    # Daou et al. (official LRW-AR)
```
`third_party/lrwar` expects: `<root>/{train,val,test}/<word>/<id>.mp4` + `<id>.csv`, `sorted_labels.txt`,
dlib landmark model `data/shape_predictor_68_face_landmarks.dat`, mean face `data/mean_face_landmarks.txt` (in the repo).
Crop params: 96x96, grayscale, landmarks 48:68, 5-frame landmark smoothing, similarity warp onto the mean face (256x256).
```bash
curl -L -o sp.bz2 http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2    # official dlib model, 64 MB
python -c "import bz2,shutil;shutil.copyfileobj(bz2.open('sp.bz2'),open('third_party/lrwar/data/shape_predictor_68_face_landmarks.dat','wb'))"
```

## 3. Pretrained LRW checkpoints (-> `checkpoints/`)
Links from the Ma et al. README (bit.ly -> Google Drive ids below). **Scripted download failed** with Drive's
"Too many users have viewed or downloaded this file recently" quota error, so these were downloaded in a browser.
| file | Drive id | size |
|---|---|---|
| `lrw_resnet18_dctcn_video.pth` | `179NgMsHo9TeZCLLtNWFVgRehDvzteMZE` | 210,597,729 B |
| `lrw_resnet18_dctcn_video_boundary.pth` | `1TGFG0dW5M3rBErgU8i0N7M1ys9YMIvgm` | 210,599,777 B |
| `lrw_resnet18_dctcn_audio_boundary.pth` | `1uaatmZKew6fOpsYlE9TRq8FUqXIqNz-B` | 181,262,753 B |
All three load with `torch.load` (keys `best_prec`, `model_state_dict`, 752 tensors each).

## 4. Dataset
Kept in place: `LRW-AR/LRW-AR/{train,val,test}/<word>/` (851 MB; not copied or moved). Source: https://osf.io/rz49x

## 5. Audit  (outputs in `reports/audit/`)
```bash
python -X utf8 scripts/audit_dataset.py --data LRW-AR/LRW-AR --out reports/audit     # ~11 min
```
Needs `ffprobe` on PATH (conda env `Library/bin`). Writes `audit_summary.json`, `audit_report.md`, `clip_table.csv`, `duplicate_pairs.csv`.

## 6. Preprocessing  (outputs in `C:\lrwar\processed\`)
```bash
python -X utf8 scripts/preprocess_lrwar.py --words إن --workers 12            # one word first
python -X utf8 scripts/make_contact_sheet.py --word إن --n 16 --frames 3 --out reports/contact_sheet_word1.png
python -X utf8 scripts/preprocess_lrwar.py --workers 16                       # everything; resumable, aborts if >2% fail
```
Per clip: `<split>/<word>/<id>.npz` (`data` uint8 [T,96,96], `landmarks` int16 [T,68,2]) and `<id>.wav` (16 kHz mono).
Logs: `preprocess_log.jsonl`, `failures.log`. Deviations from the official crop script (wrapper `src/mouth_crop.py`):
mediapipe stubbed, frames without a detected face are interpolated (official script crashes), no `cp` for annotations.

## 7. Boundary vectors
```bash
python -X utf8 -m unittest tests.test_boundaries -v
python -X utf8 -m src.boundaries --raw LRW-AR/LRW-AR --processed C:/lrwar/processed
```
Writes `<id>.boundary.npy` (uint8, one value per native frame, using each clip's real fps) + `boundary_manifest.csv`.
Only clips whose CSV has the target word exactly once get a vector.

## 8. Speaker clustering and splits
```bash
python -X utf8 scripts/speaker_cluster.py embed --face-crop        # tight face crop from saved dlib landmarks (needs step 6)
python -X utf8 scripts/speaker_cluster.py cluster --target 36      # contact sheets -> reports/speakers/
python -X utf8 scripts/speaker_cluster.py split                    # -> splits/split_*.csv
```

## 9. Results (this machine)
| step | result |
|---|---|
| audit | 19,962 clips (expected 20,000); 0 clips without audio (earlier "6" was an ffprobe-parsing bug, fixed); 976 clips not 25 fps; 18,683 kept by the official exactly-once rule (1,279 = 6.41% dropped) |
| preprocessing | 19,962/19,962 clips, 0 failures (see `C:\lrwar\processed\failures.log`); ~60 min on 16 workers incl. one restart |
| boundaries | 18,683 vectors (one per kept clip) |
| speakers | 36 clusters at cosine-distance threshold 0.52 (face-crop embeddings, KMeans 300 -> average-linkage); very unbalanced, see `reports/speakers/` |
| speaker-independent split | train 15,851 / val 1,897 / test 2,214 clips (32 / 3 / 1 clusters), `splits/split_speaker_independent.csv` |

Resilience note: a killed run left 10 truncated `.npz` and 7 truncated `.wav` files; they were detected by re-reading every file, deleted and regenerated.

## 10. Running on Colab (pilot study)
The laptop crashed under sustained GPU load, so training runs go to Colab (`colab/pilot_colab.ipynb`).
1. Push the repo (the notebook clones it; private repo -> Colab secret `GITHUB_TOKEN`).
2. Upload to Google Drive `MyDrive/LRWAR_colab/`: `cache/` (from `C:\lrwar\cache`: frames.npy, boundary.npy, index.csv,
   cache_info.json, sorted_labels.txt; audio.npy only for E4) and `checkpoints/` (3 .pth files).
3. Open the notebook in Colab, T4 runtime, run the cells top to bottom. Paths come from `configs/paths.colab.yaml`;
   runs/ and reports/ are written to Drive. Every cell is safe to re-run (finished runs skipped, interrupted ones resumed).

### 10b. Colab runner script and Pilot D
`scripts/colab_setup.sh` (run from the repo root after mounting Drive; `DRIVE` defaults to `/content/drive/MyDrive/LRWAR_colab`):
copies `cache/` (and `processed/` if present on Drive) to the runtime's local disk, skipping files already there with
the same size; clones Ma et al.'s code into `third_party/` if missing; installs `requirements-colab.txt`; prints
nvidia-smi and free disk space. Training reads the local copy; `configs/paths.colab.yaml` (set
`LRWAR_PATHS=configs/paths.colab.yaml`) writes `runs/` (incl. `last.pt`/`best.pt`) and `reports/` to Drive, so a
disconnect loses at most the current epoch.

```bash
DRIVE=/content/drive/MyDrive/LRWAR_colab bash scripts/colab_setup.sh
python -u -X utf8 -m src.speedtest --set num_workers=2            # Step 2: speed test + 2-epoch accuracy check
EXTRA="num_workers=2 channels_last=... cudnn_benchmark=..." bash scripts/pilot_D.sh   # Step 3: D1-D6 + TTA + report
```
`colab/pilot_D_colab.ipynb` runs all of it, choosing the flags from the speed test, and enforces the stop conditions.
