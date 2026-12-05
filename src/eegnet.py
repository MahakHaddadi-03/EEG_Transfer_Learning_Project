"""A compact PyTorch implementation of EEGNet for 22-channel MI-EEG."""

from __future__ import annotations

import torch
from torch import nn


class EEGNet(nn.Module):
    """Compact EEGNet-style network.

    Expected input: (batch, 1, channels, samples).
    Expected output: class logits (batch, n_classes).
    """

    def __init__(
        self,
        n_channels: int = 22,
        n_samples: int = 500,
        n_classes: int = 2,
        f1: int = 8,
        depth_multiplier: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if n_channels < 1 or n_samples < 32 or n_classes < 2:
            raise ValueError("Invalid EEGNet input dimensions")
        if f1 < 1 or depth_multiplier < 1:
            raise ValueError("f1 and depth_multiplier must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        f2 = f1 * depth_multiplier
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes

        # Learn temporal filters independently for each feature map.
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, 64), padding="same", bias=False),
            nn.BatchNorm2d(f1),
        )

        # Learn spatial filters across all EEG channels (depthwise convolution).
        self.spatial = nn.Sequential(
            nn.Conv2d(
                f1,
                f2,
                kernel_size=(n_channels, 1),
                groups=f1,
                bias=False,
            ),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )

        # Depthwise temporal filtering followed by pointwise feature mixing.
        self.separable = nn.Sequential(
            nn.Conv2d(
                f2,
                f2,
                kernel_size=(1, 16),
                padding="same",
                groups=f2,
                bias=False,
            ),
            nn.Conv2d(f2, f2, kernel_size=1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )

        # Compute the flattened size from the configured sample count.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            features = self._forward_features(dummy)
            flattened = int(features.numel())
        self.classifier = nn.Linear(flattened, n_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return x.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("Expected input shape (batch, 1, channels, samples)")
        if x.shape[1] != 1 or x.shape[2] != self.n_channels or x.shape[3] != self.n_samples:
            raise ValueError(
                f"Expected (batch, 1, {self.n_channels}, {self.n_samples}), "
                f"received {tuple(x.shape)}"
            )
        return self.classifier(self._forward_features(x))
