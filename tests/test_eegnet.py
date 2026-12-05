"""Tests for the compact EEGNet architecture and training helpers."""

import numpy as np
import torch

from src.eegnet import EEGNet
from src import eegnet_baseline as baseline


def test_eegnet_output_shape():
    model = EEGNet(n_channels=22, n_samples=500, n_classes=2)
    x = torch.randn(4, 1, 22, 500)
    y = model(x)
    assert y.shape == (4, 2)


def test_eegnet_rejects_wrong_input_shape():
    model = EEGNet()
    x = torch.randn(4, 1, 21, 500)
    try:
        model(x)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for incorrect channel count")


def test_training_one_epoch_on_synthetic_data():
    rng = np.random.default_rng(7)
    X = rng.normal(0, 10, size=(12, 22, 500)).astype(np.float32)
    y = np.array([0, 1] * 6, dtype=np.int64)
    loader = baseline._make_loader(X * 1e-6, y, batch_size=4, shuffle=True, seed=7)
    model = EEGNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    loss = baseline._train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu"))
    assert np.isfinite(loss)
    assert loss > 0
