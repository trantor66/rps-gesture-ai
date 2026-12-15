# Project Spec: Gesture-Controlled Rock-Paper-Scissors (AI Course Project)

## 1. Goal & Scope
Build an end-to-end interactive Rock-Paper-Scissors web game driven by real-time webcam gesture recognition, paired with reproducible machine learning / deep learning comparative experiments.
- Classes (4): `rock`, `paper`, `scissors`, `none`
- Tech Stack: Python 3.10+, PyTorch, MediaPipe Hands, Scikit-Learn, FastAPI, Vanilla HTML5/CSS/JS (Canvas + getUserMedia). No React/Node build pipeline.

## 2. Directory Structure
- `data/`: Scripts for downloading `ntsrigaud/hagrid-subset` (filtering `fist`, `peace`, `palm`, `no_gesture`), local webcam data collection (`collect_data.py`), MediaPipe 21-keypoint extraction & normalization, and leakage-free train/val/test splitting (grouped by user/session).
- `ml/`: Unified experiment runner (`run_experiments.py`) with fixed random seed comparing 4 models on identical splits:
  1. `svm`: MediaPipe normalized 21 keypoints (63-dim) + RBF SVM
  2. `mlp`: MediaPipe keypoints + PyTorch 3-layer MLP (with coordinate jitter/scale augmentation)
  3. `cnn1d`: MediaPipe keypoints + PyTorch 1D-CNN
  4. `mobilenetv3`: Cropped hand image + fine-tuned MobileNetV3-Small
- `checkpoints/`: Saved best model weights (`.pkl` / `.pt`).
- `results/`: Auto-generated `metrics.csv` (Accuracy, Macro-F1, avg inference latency in ms), confusion matrix PNGs, training curves PNGs, and 10 misclassified sample images per model for error analysis.
- `backend/`: FastAPI server (`app.py`) exposing `/models` and `/predict` (accepts base64 frame or keypoints, supports runtime model switching between `mlp`, `svm`, `cnn1d`, `mobilenetv3`, returns predicted label, class probabilities, and inference time in ms).
- `frontend/`: Static `index.html`, `style.css`, `app.js` implementing:
  - Live webcam preview + hand landmark overlay (optional)
  - Real-time gesture prediction, confidence bar chart, and inference latency display
  - Model selector dropdown (live switch)
  - Rock-Paper-Scissors game loop (3-second countdown, Player vs AI, score & win-streak tracker, majority-vote smoothing over last 5 frames)

## 3. Coding Constraints
- Ensure deterministic seeds and strict train/val/test separation without data leakage.
- Keep frontend zero-dependency (vanilla JS/CSS) so it can be served directly by FastAPI `StaticFiles`.
- Provide a clear `README.md` with setup, data preparation, training, and launch commands.
