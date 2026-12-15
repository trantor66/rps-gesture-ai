"""FastAPI inference server for Gesture-Controlled Rock-Paper-Scissors."""

from __future__ import annotations

import base64
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

from data.hand_features import CLASSES, HandExtractor
from ml.models import GestureCNN1D, GestureMLP, build_mobilenetv3

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
FRONTEND_DIR = ROOT_DIR / "frontend"

MOBILENET_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ModelRegistry:
    """Holds loaded models, MediaPipe extractor, and thread locks."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models: dict[str, Any] = {}
        self.metrics: dict[str, dict[str, Any]] = {}
        self.extractor: HandExtractor | None = None
        self.mp_lock = threading.Lock()

    def load_all(self) -> None:
        self.extractor = HandExtractor()

        svm_path = CKPT_DIR / "svm.pkl"
        if svm_path.exists():
            self.models["svm"] = joblib.load(svm_path)

        mlp_path = CKPT_DIR / "mlp.pt"
        if mlp_path.exists():
            mlp = GestureMLP(num_classes=len(CLASSES)).to(self.device)
            mlp.load_state_dict(torch.load(mlp_path, map_location=self.device))
            mlp.eval()
            self.models["mlp"] = mlp

        cnn_path = CKPT_DIR / "cnn1d.pt"
        if cnn_path.exists():
            cnn = GestureCNN1D(num_classes=len(CLASSES)).to(self.device)
            cnn.load_state_dict(torch.load(cnn_path, map_location=self.device))
            cnn.eval()
            self.models["cnn1d"] = cnn

        mn_path = CKPT_DIR / "mobilenetv3.pt"
        if mn_path.exists():
            mn = build_mobilenetv3(num_classes=len(CLASSES), pretrained=False).to(self.device)
            mn.load_state_dict(torch.load(mn_path, map_location=self.device))
            mn.eval()
            self.models["mobilenetv3"] = mn

        metrics_csv = RESULTS_DIR / "metrics.csv"
        if metrics_csv.exists():
            df = pd.read_csv(metrics_csv)
            for _, row in df.iterrows():
                self.metrics[str(row["model"])] = {
                    "accuracy": float(row["accuracy"]),
                    "f1_macro": float(row["f1_macro"]),
                    "avg_latency_ms": float(row["avg_latency_ms"]),
                }

    def close(self) -> None:
        if self.extractor is not None:
            self.extractor.close()
            self.extractor = None


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_: FastAPI):
    registry.load_all()
    try:
        yield
    finally:
        registry.close()


app = FastAPI(title="RPS Gesture Recognition API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    model: str = "mlp"
    image: str | None = None
    keypoints: list[float] | None = None


def decode_base64_image(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw_bytes = base64.b64decode(data_url)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image data")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@app.get("/models")
def list_models() -> dict[str, Any]:
    available = list(registry.models.keys())
    default_model = "mlp" if "mlp" in available else (available[0] if available else "")
    return {
        "models": available,
        "default": default_model,
        "classes": CLASSES,
        "device": str(registry.device),
        "metrics": registry.metrics,
    }


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    if req.model not in registry.models:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{req.model}' not available. Choose from: {list(registry.models.keys())}",
        )
    if req.image is None and req.keypoints is None:
        raise HTTPException(status_code=400, detail="Provide either 'image' or 'keypoints'.")

    t_start = time.perf_counter()
    has_hand = True
    landmarks_2d: list[list[float]] = []
    crop_rgb: np.ndarray | None = None

    if req.keypoints is not None:
        if len(req.keypoints) != 63:
            raise HTTPException(status_code=400, detail="'keypoints' must have length 63.")
        feat_63 = np.asarray(req.keypoints, dtype=np.float32)
        if req.model == "mobilenetv3":
            raise HTTPException(status_code=400, detail="mobilenetv3 requires an 'image' input.")
    else:
        assert req.image is not None
        try:
            rgb = decode_base64_image(req.image)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode image: {exc}") from exc

        if registry.extractor is None:
            raise HTTPException(status_code=503, detail="MediaPipe extractor not initialized.")
        with registry.mp_lock:
            feat_63, crop_rgb, raw_lm, has_hand = registry.extractor.extract(rgb, crop_size=224)
        if raw_lm is not None:
            landmarks_2d = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in raw_lm]

    # Run selected model and measure pure model inference time
    model_obj = registry.models[req.model]
    if req.model == "svm":
        t_inf0 = time.perf_counter()
        probs_arr = model_obj.predict_proba(feat_63.reshape(1, -1))[0]
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    elif req.model in ("mlp", "cnn1d"):
        x_tensor = torch.from_numpy(feat_63).unsqueeze(0).to(registry.device)
        with torch.no_grad():
            if registry.device.type == "cuda":
                torch.cuda.synchronize()
            t_inf0 = time.perf_counter()
            probs_arr = torch.softmax(model_obj(x_tensor), dim=1)[0].cpu().numpy()
            if registry.device.type == "cuda":
                torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    elif req.model == "mobilenetv3":
        assert crop_rgb is not None
        pil_img = Image.fromarray(crop_rgb)
        x_tensor = MOBILENET_TF(pil_img).unsqueeze(0).to(registry.device)
        with torch.no_grad():
            if registry.device.type == "cuda":
                torch.cuda.synchronize()
            t_inf0 = time.perf_counter()
            probs_arr = torch.softmax(model_obj(x_tensor), dim=1)[0].cpu().numpy()
            if registry.device.type == "cuda":
                torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported model: {req.model}")

    pred_idx = int(np.argmax(probs_arr))
    probs_dict = {cls: round(float(probs_arr[i]), 4) for i, cls in enumerate(CLASSES)}
    total_ms = (time.perf_counter() - t_start) * 1000.0

    return {
        "label": CLASSES[pred_idx],
        "probabilities": probs_dict,
        "inference_ms": round(inf_ms, 3),
        "total_ms": round(total_ms, 2),
        "has_hand": has_hand,
        "landmarks": landmarks_2d,
        "model": req.model,
    }


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
