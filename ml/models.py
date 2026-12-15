"""Model architectures for the 4-class Rock-Paper-Scissors comparative experiments."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class GestureMLP(nn.Module):
    """3-layer MLP over 63-dim normalized MediaPipe hand keypoints."""

    def __init__(self, in_dim: int = 63, num_classes: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GestureCNN1D(nn.Module):
    """1D-CNN treating 21 hand landmarks as a sequence of length 21 with 3 channels (x, y, z)."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 63) -> (B, 21, 3) -> (B, 3, 21)
        seq = x.view(x.size(0), 21, 3).transpose(1, 2).contiguous()
        return self.classifier(self.features(seq))


def build_mobilenetv3(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    """Fine-tunable MobileNetV3-Small for 224x224 cropped hand images."""
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model
