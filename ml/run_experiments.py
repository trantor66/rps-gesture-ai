"""Unified reproducible experiment runner for the 4 Rock-Paper-Scissors models."""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from data.hand_features import CLASSES, CLASS_TO_IDX
from ml.models import GestureCNN1D, GestureMLP, build_mobilenetv3

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class KeypointDataset(Dataset):
    """Dataset of 63-dim normalized MediaPipe keypoints with optional train augmentation."""

    def __init__(self, features: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx].copy()
        if self.augment and np.any(x != 0.0):
            pts = x.reshape(21, 3)
            # Random horizontal flip (left/right hand & mirror invariance)
            if np.random.rand() < 0.5:
                pts[:, 0] = -pts[:, 0]
            # Random Z-axis flip (simulates palm-facing vs back-of-hand depth inversion)
            if np.random.rand() < 0.5:
                pts[:, 2] = -pts[:, 2]
            # Random 2D rotation in XY plane (-180 to +180 deg) for orientation invariance
            theta = np.random.uniform(-np.pi, np.pi)
            c, s = float(np.cos(theta)), float(np.sin(theta))
            rx = c * pts[:, 0] - s * pts[:, 1]
            ry = s * pts[:, 0] + c * pts[:, 1]
            pts[:, 0] = rx
            pts[:, 1] = ry
            scale = np.random.uniform(0.90, 1.10)
            jitter = np.random.normal(0.0, 0.015, size=pts.shape).astype(np.float32)
            pts = pts * scale + jitter
            x = pts.reshape(-1)
        return torch.from_numpy(x), torch.tensor(self.labels[idx], dtype=torch.long)


class CropImageDataset(Dataset):
    """Dataset of 224x224 cropped hand images for MobileNetV3-Small."""

    def __init__(self, paths: list[str], labels: np.ndarray, transform: transforms.Compose) -> None:
        self.paths = paths
        self.labels = labels.astype(np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), torch.tensor(self.labels[idx], dtype=torch.long)


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_dir: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=150)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(out_dir / f"cm_{model_name}.png")
    plt.close(fig)


def save_training_curves(history: dict[str, list[float]], model_name: str, out_dir: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=150)

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"], label="Val Loss")
    ax1.set_title(f"{model_name} Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train Acc")
    ax2.plot(epochs, history["val_acc"], label="Val Acc")
    ax2.set_title(f"{model_name} Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_dir / f"curves_{model_name}.png")
    plt.close(fig)


def save_error_samples(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    model_name: str,
    out_dir: Path,
    max_samples: int = 10,
) -> None:
    err_idx = np.where(y_true != y_pred)[0]
    if len(err_idx) == 0:
        return

    chosen = err_idx[:max_samples]
    cols = min(5, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0), dpi=140)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax_i, ax in enumerate(axes_arr):
        ax.axis("off")
        if ax_i >= len(chosen):
            continue
        idx = chosen[ax_i]
        img_path = str(test_df.iloc[idx]["crop_path"])
        bgr = cv2.imread(img_path)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
        t_lbl = CLASSES[int(y_true[idx])]
        p_lbl = CLASSES[int(y_pred[idx])]
        conf = float(probs[idx, int(y_pred[idx])])
        ax.set_title(f"T:{t_lbl} | P:{p_lbl}\n({conf:.2f})", fontsize=9)

    fig.suptitle(f"Misclassified Samples — {model_name} (n={len(err_idx)})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / f"errors_{model_name}.png")
    plt.close(fig)


def evaluate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    avg_latency_ms: float,
    model_name: str,
    test_df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, object]:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    save_confusion_matrix(y_true, y_pred, model_name, out_dir)
    save_error_samples(test_df, y_true, y_pred, probs, model_name, out_dir)
    return {
        "model": model_name,
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "avg_latency_ms": round(float(avg_latency_ms), 3),
        "num_test": int(len(y_true)),
    }


def run_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_df: pd.DataFrame,
    ckpt_dir: Path,
    out_dir: Path,
    seed: int,
) -> dict[str, object]:
    print("\n=== Running Exp 1: SVM (RBF) ===")
    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=seed),
    )
    clf.fit(X_train, y_train)
    joblib.dump(clf, ckpt_dir / "svm.pkl")

    # Measure per-sample inference latency
    latencies = []
    probs_list = []
    for i in range(len(X_test)):
        sample = X_test[i : i + 1]
        t0 = time.perf_counter()
        p = clf.predict_proba(sample)[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        probs_list.append(p)

    probs = np.vstack(probs_list)
    y_pred = probs.argmax(axis=1)
    return evaluate_metrics(y_test, y_pred, probs, float(np.mean(latencies)), "svm", test_df, out_dir)


def train_torch_keypoint_model(
    model_name: str,
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_df: pd.DataFrame,
    ckpt_dir: Path,
    out_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> dict[str, object]:
    print(f"\n=== Running {model_name} ===")
    train_ds = KeypointDataset(X_train, y_train, augment=True)
    val_ds = KeypointDataset(X_val, y_val, augment=False)
    test_ds = KeypointDataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_path = ckpt_dir / f"{model_name}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * bx.size(0)
            tr_correct += int((logits.argmax(1) == by).sum().item())
            tr_total += bx.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                va_loss += float(loss.item()) * bx.size(0)
                va_correct += int((logits.argmax(1) == by).sum().item())
                va_total += bx.size(0)

        tr_acc = tr_correct / max(tr_total, 1)
        va_acc = va_correct / max(va_total, 1)
        history["train_loss"].append(tr_loss / max(tr_total, 1))
        history["val_loss"].append(va_loss / max(va_total, 1))
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), best_path)

    save_training_curves(history, model_name, out_dir)
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    latencies = []
    probs_list = []
    with torch.no_grad():
        for i in range(len(test_ds)):
            bx, _ = test_ds[i]
            bx = bx.unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p = torch.softmax(model(bx), dim=1)[0].cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            probs_list.append(p)

    probs = np.vstack(probs_list)
    y_pred = probs.argmax(axis=1)
    return evaluate_metrics(y_test, y_pred, probs, float(np.mean(latencies)), model_name, test_df, out_dir)


def run_mobilenetv3(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ckpt_dir: Path,
    out_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> dict[str, object]:
    print("\n=== Running Exp 4: MobileNetV3-Small ===")
    norm_mean = [0.485, 0.456, 0.406]
    norm_std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(180),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std),
    ])

    y_train = train_df["label"].map(CLASS_TO_IDX).to_numpy()
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy()
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy()

    train_ds = CropImageDataset(train_df["crop_path"].tolist(), y_train, train_tf)
    val_ds = CropImageDataset(val_df["crop_path"].tolist(), y_val, eval_tf)
    test_ds = CropImageDataset(test_df["crop_path"].tolist(), y_test, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_mobilenetv3(num_classes=len(CLASSES), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_path = ckpt_dir / "mobilenetv3.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * bx.size(0)
            tr_correct += int((logits.argmax(1) == by).sum().item())
            tr_total += bx.size(0)
        scheduler.step()

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                va_loss += float(loss.item()) * bx.size(0)
                va_correct += int((logits.argmax(1) == by).sum().item())
                va_total += bx.size(0)

        tr_acc = tr_correct / max(tr_total, 1)
        va_acc = va_correct / max(va_total, 1)
        history["train_loss"].append(tr_loss / max(tr_total, 1))
        history["val_loss"].append(va_loss / max(va_total, 1))
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"  Epoch {epoch:02d}/{epochs} | train_acc={tr_acc:.4f} val_acc={va_acc:.4f}")

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), best_path)

    save_training_curves(history, "mobilenetv3", out_dir)
    model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    latencies = []
    probs_list = []
    with torch.no_grad():
        for i in range(len(test_ds)):
            bx, _ = test_ds[i]
            bx = bx.unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p = torch.softmax(model(bx), dim=1)[0].cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            probs_list.append(p)

    probs = np.vstack(probs_list)
    y_pred = probs.argmax(axis=1)
    return evaluate_metrics(y_test, y_pred, probs, float(np.mean(latencies)), "mobilenetv3", test_df, out_dir)


def save_comparison_chart(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)

    x = np.arange(len(metrics_df))
    w = 0.35
    ax1.bar(x - w / 2, metrics_df["accuracy"], width=w, label="Accuracy", color="#2563eb")
    ax1.bar(x + w / 2, metrics_df["f1_macro"], width=w, label="Macro-F1", color="#10b981")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_df["model"])
    ax1.set_ylim(0, 1.08)
    ax1.set_title("Test Accuracy & Macro-F1")
    ax1.legend()

    ax2.bar(x, metrics_df["avg_latency_ms"], color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_df["model"])
    ax2.set_ylabel("Latency (ms / sample)")
    ax2.set_title("Average Inference Latency (Lower is Faster)")

    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-model comparative experiments.")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/dataset.csv"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kp-epochs", type=int, default=40)
    parser.add_argument("--img-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    set_seed(args.seed)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.dataset)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    feat_cols = [f"f{i}" for i in range(63)]
    X_train = train_df[feat_cols].to_numpy(dtype=np.float32)
    y_train = train_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    X_val = val_df[feat_cols].to_numpy(dtype=np.float32)
    y_val = val_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    X_test = test_df[feat_cols].to_numpy(dtype=np.float32)
    y_test = test_df["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Train={len(train_df)} Val={len(val_df)} Test={len(test_df)}")

    results = [
        run_svm(X_train, y_train, X_test, y_test, test_df, args.ckpt_dir, args.out_dir, args.seed),
        train_torch_keypoint_model(
            "mlp", GestureMLP(), X_train, y_train, X_val, y_val, X_test, y_test,
            test_df, args.ckpt_dir, args.out_dir, device, args.kp_epochs, args.batch_size,
        ),
        train_torch_keypoint_model(
            "cnn1d", GestureCNN1D(), X_train, y_train, X_val, y_val, X_test, y_test,
            test_df, args.ckpt_dir, args.out_dir, device, args.kp_epochs, args.batch_size,
        ),
        run_mobilenetv3(
            train_df, val_df, test_df, args.ckpt_dir, args.out_dir,
            device, args.img_epochs, args.batch_size,
        ),
    ]

    metrics_df = pd.DataFrame(results)
    metrics_csv = args.out_dir / "metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    save_comparison_chart(metrics_df, args.out_dir)

    print("\n=== Final Comparative Results ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics to {metrics_csv}")


if __name__ == "__main__":
    main()
