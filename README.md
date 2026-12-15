# Gesture-Controlled Rock-Paper-Scissors (AI Course Project)

End-to-end interactive Rock-Paper-Scissors web game driven by real-time webcam gesture recognition (`rock`, `paper`, `scissors`, `none`), paired with reproducible machine learning and deep learning comparative experiments.

> **Quick Start for Teammates / Graders:** This repository already includes the trained model weights in `checkpoints/` (`svm.pkl`, `mlp.pt`, `cnn1d.pt`, `mobilenetv3.pt`) and `data/hand_landmarker.task`. You do **not** need to re-download the dataset or retrain to run the web demo!

## Quick Start (Run the Web Game Directly)

```powershell
git clone https://github.com/trantor66/rps-gesture-ai.git
cd rps-gesture-ai
python -m venv .venv
.\.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser and click **开启摄像头**.

## Project Structure

```text
.
├── backend/
│   └── app.py                # FastAPI server (/models, /predict, StaticFiles)
├── checkpoints/              # Saved best model weights (.pkl / .pt)
├── data/
│   ├── download_hagrid.py    # Download 4-class subset from ntsrigaud/hagrid-subset
│   ├── collect_data.py       # OpenCV local webcam data collection (grouped by user/session)
│   ├── hand_features.py      # MediaPipe HandLandmarker 21-keypoint normalization & hand cropping
│   └── prepare_dataset.py    # Feature extraction & leakage-free train/val/test split
├── frontend/
│   ├── index.html            # Zero-dependency Vanilla HTML5/CSS/JS game UI
│   ├── style.css
│   └── app.js
├── ml/
│   ├── models.py             # GestureMLP, GestureCNN1D, MobileNetV3-Small
│   └── run_experiments.py    # Unified comparative experiment runner (seed=42)
├── results/                  # metrics.csv, confusion matrices, training curves, error samples
├── requirements.txt
└── spec.md
```

## 1. Environment Setup

Requires **Python 3.10+** (tested with Python 3.12.13 and PyTorch 2.10.0+cu128).

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Download the MediaPipe HandLandmarker model bundle into `data/hand_landmarker.task` if not already present:

```powershell
curl.exe -L -o data\hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## 2. Data Preparation

### A. Download Public Dataset (`ntsrigaud/hagrid-subset`)
Filters `fist` (`rock`), `palm` (`paper`), `peace` (`scissors`), and `no_gesture` (`none`):

```powershell
python -m data.download_hagrid --workers 12
```

### B. Optional: Collect Local Webcam Data
Each collector/session uses a unique `--user` and `--session` so `prepare_dataset.py` keeps all frames from the same session in a single split (preventing data leakage):

```powershell
python -m data.collect_data --user memberA --session s1
```
Controls: `1` (`rock`), `2` (`paper`), `3` (`scissors`), `4` (`none`), `Space` (toggle burst capture), `s` (single frame), `q` (quit).

### C. Extract Keypoints, Crop Hands & Build Splits

```powershell
python -m data.prepare_dataset
```

Outputs `data/processed/dataset.csv`, `data/processed/stats.json`, and `224x224` crops in `data/processed/crops/`.

## 3. Run Comparative Experiments

Trains and evaluates 4 models on identical `train / val / test` splits with fixed random seed `42`:

```powershell
python -m ml.run_experiments --seed 42 --kp-epochs 40 --img-epochs 12 --batch-size 32
```

- Checkpoints saved to `checkpoints/` (`svm.pkl`, `mlp.pt`, `cnn1d.pt`, `mobilenetv3.pt`).
- Metrics and plots saved to `results/` (`metrics.csv`, `model_comparison.png`, `cm_*.png`, `curves_*.png`, `errors_*.png`).

### Latest Test Results (`num_test = 462`)

- `results/metrics.csv` (baseline without 360° rotation augmentation): `mlp` & `mobilenetv3` reached `0.9567` Accuracy.
- `results/metrics_v2.csv` (with ±180° rotation + horizontal flip augmentation for `mlp`/`cnn1d`/`mobilenetv3`, see `DEVLOG.md`):

| Model | Accuracy | Macro-F1 | Avg Latency (ms/sample) |
| --- | :---: | :---: | :---: |
| `svm` (no rotation aug) | 0.9502 | 0.9497 | 0.182 |
| `mlp` (±180° aug) | 0.9416 | 0.9418 | 0.410 |
| `cnn1d` (±180° aug) | 0.9329 | 0.9329 | 0.410 |
| `mobilenetv3` (±180° aug) | 0.9307 | 0.9310 | 10.300 |

## 4. Launch Web Application

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser, click **开启摄像头**, and play Rock-Paper-Scissors with real-time model switching (`mlp`, `svm`, `cnn1d`, `mobilenetv3`).
