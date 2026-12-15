"""Shared MediaPipe HandLandmarker extraction, normalization, and hand cropping."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"
CLASSES = ["rock", "paper", "scissors", "none"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """Translate wrist (idx 0) to origin and scale by max L2 distance -> (63,) float32."""
    pts = np.asarray(landmarks, dtype=np.float32).reshape(21, 3)
    pts = pts - pts[0:1, :]
    scale = float(np.linalg.norm(pts, axis=1).max())
    if scale > 1e-6:
        pts = pts / scale
    return pts.reshape(-1).astype(np.float32)


def crop_hand_from_landmarks(
    rgb_img: np.ndarray,
    landmarks: np.ndarray | None,
    pad: float = 0.25,
    out_size: int = 224,
) -> np.ndarray:
    """Crop a square hand region (or center crop if no hand) and resize to out_size."""
    h, w = rgb_img.shape[:2]
    if landmarks is not None:
        xs = landmarks[:, 0] * w
        ys = landmarks[:, 1] * h
        x1, x2 = float(xs.min()), float(xs.max())
        y1, y2 = float(ys.min()), float(ys.max())
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        side = max(x2 - x1, y2 - y1, 32.0) * (1.0 + 2.0 * pad)
    else:
        cx, cy = 0.5 * w, 0.5 * h
        side = float(min(h, w)) * 0.8

    half = 0.5 * side
    left = max(0, int(round(cx - half)))
    top = max(0, int(round(cy - half)))
    right = min(w, int(round(cx + half)))
    bottom = min(h, int(round(cy + half)))

    if right <= left or bottom <= top:
        crop = rgb_img
    else:
        crop = rgb_img[top:bottom, left:right]

    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


class HandExtractor:
    """Wrapper around MediaPipe HandLandmarker (Tasks API)."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        min_detection_confidence: float = 0.4,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. "
                "Download hand_landmarker.task into data/ first."
            )
        # Use model_asset_buffer so non-ASCII Windows paths (e.g. user home dir) work reliably
        base_options = mp_python.BaseOptions(model_asset_buffer=model_path.read_bytes())
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_detection_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def extract(
        self, rgb_img: np.ndarray, crop_size: int = 224
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, bool]:
        """Extract 63-dim normalized landmarks, 224x224 RGB crop, raw (21,3) landmarks, and has_hand."""
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_img))
        result = self._landmarker.detect(mp_img)

        if result.hand_landmarks:
            lm_list = result.hand_landmarks[0]
            raw = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
            feat = normalize_landmarks(raw)
            crop = crop_hand_from_landmarks(rgb_img, raw, out_size=crop_size)
            return feat, crop, raw, True

        feat = np.zeros(63, dtype=np.float32)
        crop = crop_hand_from_landmarks(rgb_img, None, out_size=crop_size)
        return feat, crop, None, False

    def close(self) -> None:
        self._landmarker.close()
