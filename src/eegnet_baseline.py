"""Stage 5: zero-shot cross-subject/cross-session EEGNet baseline.

For each LOSO fold:
- Train/validate only on Session T of the eight source subjects.
- Use one source subject as a subject-wise validation set to choose epoch count.
- Refit a fresh model on all eight source subjects for that fixed epoch count.
- Evaluate once on Session E of the held-out target subject.
- Never load target Session T; target labels are used only for final metrics.

Run from the project root:
    python -m src.eegnet_baseline --subjects 1 2
    python -m src.eegnet_baseline
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.csp_lda_baseline import make_trial_mask, _load_and_validate
from src.eegnet import EEGNet

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "bci2a"
LABEL_DIR = PROJECT_ROOT / "data" / "raw" / "BCI_IV_2a_labels"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "stage5_eegnet"
SUBJECTS = tuple(range(1, 10))

DEFAULT_CONFIG = {
    "seed": 42,
    "max_epochs": 100,
    "patience": 15,
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 16,
    "f1": 8,
    "depth_multiplier": 2,
    "dropout": 0.25,
    "rejected_policy": "exclude",
    "input_scale": 1e-6,  # processed signals are stored in microvolts; convert to volts
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _check_channel_compatibility(source_sessions: list[tuple[str, dict]], target: dict, target_stem: str) -> None:
    reference = [str(c) for c in source_sessions[0][1]["ch_names"].tolist()]
    for stem, session in source_sessions[1:]:
        names = [str(c) for c in session["ch_names"].tolist()]
        if names != reference:
            raise ValueError(f"Channel names/order mismatch: {stem} differs from {source_sessions[0][0]}")
    target_names = [str(c) for c in target["ch_names"].tolist()]
    if target_names != reference:
        raise ValueError(f"Channel names/order mismatch: {target_stem} differs from source")


def _collect_binary_data(session: dict, rejected_policy: str) -> tuple[np.ndarray, np.ndarray]:
    mask = make_trial_mask(session, rejected_policy=rejected_policy)
    X = np.asarray(session["X"], dtype=np.float32)[mask]
    y = np.asarray(session["y"], dtype=np.int64)[mask]
    if X.ndim != 3 or X.shape[1:] != (22, 500):
        raise ValueError(f"Expected (trials, 22, 500), got {X.shape}")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Selected data must contain both classes 0 and 1")
    return X, y


def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    # Add the singleton CNN input dimension: (N, 1, 22, 500).
    x_tensor = torch.from_numpy(X[:, None, :, :].copy()).float()
    y_tensor = torch.from_numpy(y.copy()).long()
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=False,
    )


def _train_one_epoch(model: nn.Module, loader: DataLoader, optimizer, criterion, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=False)
        yb = yb.to(device, non_blocking=False)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(yb)
        total_items += len(yb)
    return total_loss / max(total_items, 1)


def _evaluate_loss(model: nn.Module, loader: DataLoader, criterion, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    correct = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total_items += len(yb)
    return total_loss / max(total_items, 1), correct / max(total_items, 1)


def _fit_with_early_stopping(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    config: dict,
    device: torch.device,
    seed: int,
) -> int:
    """Return the best epoch using source-subject validation only."""
    set_seed(seed)
    scale = float(config["input_scale"])
    train_loader = _make_loader(X_train * scale, y_train, config["batch_size"], True, seed)
    val_loader = _make_loader(X_val * scale, y_val, config["batch_size"], False, seed)
    model = EEGNet(f1=config["f1"], depth_multiplier=config["depth_multiplier"], dropout=config["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_epoch = 1
    epochs_without_improvement = 0
    for epoch in range(1, config["max_epochs"] + 1):
        _train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_accuracy = _evaluate_loss(model, val_loader, criterion, device)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config["patience"]:
            break
    return best_epoch


def _fit_final_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    epochs: int,
    config: dict,
    device: torch.device,
    seed: int,
) -> EEGNet:
    """Fit a fresh model on all source subjects for the selected epoch count."""
    set_seed(seed + 1)
    train_loader = _make_loader(
        X_train * float(config["input_scale"]), y_train,
        config["batch_size"], True, seed + 1,
    )
    model = EEGNet(f1=config["f1"], depth_multiplier=config["depth_multiplier"], dropout=config["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        _train_one_epoch(model, train_loader, optimizer, criterion, device)
    return model


def _predict(model: nn.Module, X: np.ndarray, *, config: dict, device: torch.device, batch_size: int) -> np.ndarray:
    dummy_y = np.zeros(len(X), dtype=np.int64)
    loader = _make_loader(X * float(config["input_scale"]), dummy_y, batch_size, False, 0)
    model.eval()
    predictions = []
    with torch.no_grad():
        for xb, _ in loader:
            logits = model(xb.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions).astype(np.int64)


def run_loso(
    *,
    processed_dir: str | Path = PROCESSED_DIR,
    label_dir: str | Path = LABEL_DIR,
    output_dir: str | Path = OUTPUT_DIR,
    subjects: Iterable[int] = SUBJECTS,
    device_name: str = "auto",
    config_overrides: dict | None = None,
) -> tuple[list[dict], dict]:
    subjects = tuple(int(s) for s in subjects)
    if len(subjects) < 3 or len(set(subjects)) != len(subjects):
        raise ValueError("Provide at least three unique subjects (one target, one validation, one training)")
    if any(s not in SUBJECTS for s in subjects):
        raise ValueError("Subject IDs must be in 1..9")

    config = {**DEFAULT_CONFIG, **(config_overrides or {})}
    if config["rejected_policy"] not in {"exclude", "include"}:
        raise ValueError("rejected_policy must be 'exclude' or 'include'")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.set_num_threads(2)

    rows: list[dict] = []
    for fold_index, target in enumerate(subjects):
        source_sessions = []
        for source in subjects:
            if source == target:
                continue
            stem = f"A{source:02d}T"
            source_sessions.append((stem, _load_and_validate(stem, Path(processed_dir), Path(label_dir))))
        target_stem = f"A{target:02d}E"
        target_session = _load_and_validate(target_stem, Path(processed_dir), Path(label_dir))
        _check_channel_compatibility(source_sessions, target_session, target_stem)

        source_data = {}
        for stem, session in source_sessions:
            source_data[stem] = _collect_binary_data(session, config["rejected_policy"])

        # Rotate the held-out validation subject across LOSO folds.
        # Validation remains subject-wise and never includes the target subject.
        validation_index = fold_index % len(source_sessions)
        validation_stem = source_sessions[validation_index][0]
        X_val, y_val = source_data[validation_stem]
        train_stems = [stem for stem, _ in source_sessions if stem != validation_stem]
        X_train_inner = np.concatenate([source_data[s][0] for s in train_stems], axis=0)
        y_train_inner = np.concatenate([source_data[s][1] for s in train_stems], axis=0)
        if set(np.unique(y_train_inner)) != {0, 1}:
            raise ValueError("Inner source training split must contain both classes")

        best_epoch = _fit_with_early_stopping(
            X_train_inner, y_train_inner, X_val, y_val,
            config=config, device=device, seed=int(config["seed"]) + fold_index,
        )

        # Refit on all source subjects. Target subject's Session T is never loaded.
        X_source_all = np.concatenate([source_data[s][0] for s, _ in source_sessions], axis=0)
        y_source_all = np.concatenate([source_data[s][1] for s, _ in source_sessions], axis=0)
        model = _fit_final_model(
            X_source_all, y_source_all, epochs=best_epoch,
            config=config, device=device, seed=int(config["seed"]) + fold_index,
        )

        X_test, y_test = _collect_binary_data(target_session, config["rejected_policy"])
        y_pred = _predict(model, X_test, config=config, device=device, batch_size=config["batch_size"])

        row = {
            "target_subject": f"A{target:02d}",
            "method": "zero_shot_cross_subject_cross_session_EEGNet",
            "validation_subject": validation_stem[:3],
            "selected_epochs": int(best_epoch),
            "device": str(device),
            "rejected_policy": config["rejected_policy"],
            "n_source_subjects": len(source_sessions),
            "n_train_trials": int(len(y_source_all)),
            "n_test_trials": int(len(y_test)),
            "n_test_left": int(np.sum(y_test == 0)),
            "n_test_right": int(np.sum(y_test == 1)),
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "cohen_kappa": float(cohen_kappa_score(y_test, y_pred)),
        }
        rows.append(row)
        print(
            f"[{row['target_subject']}] val={row['validation_subject']} "
            f"epochs={best_epoch} train={len(y_source_all)} test={len(y_test)} "
            f"acc={row['accuracy']:.4f} bacc={row['balanced_accuracy']:.4f} "
            f"kappa={row['cohen_kappa']:.4f} device={device}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metric_names = ("accuracy", "balanced_accuracy", "cohen_kappa")
    summary = {
        "method": "zero_shot_cross_subject_cross_session_EEGNet",
        "config": config,
        "device": str(device),
        "n_subjects": len(rows),
        "metrics": {
            metric: {
                "mean": float(np.mean([r[metric] for r in rows])),
                "sd": float(np.std([r[metric] for r in rows], ddof=1)),
            }
            for metric in metric_names
        },
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "fold_results_eegnet.csv"
    summary_path = output_dir / "summary_eegnet.json"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary["results_file"] = results_path.name
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {results_path}")
    print(f"[saved] {summary_path}")
    return rows, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", type=int, default=list(SUBJECTS))
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--label-dir", type=Path, default=LABEL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_CONFIG["max_epochs"])
    parser.add_argument("--patience", type=int, default=DEFAULT_CONFIG["patience"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    args = parser.parse_args(argv)
    overrides = {
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
    }
    run_loso(
        processed_dir=args.processed_dir,
        label_dir=args.label_dir,
        output_dir=args.output_dir,
        subjects=args.subjects,
        device_name=args.device,
        config_overrides=overrides,
    )


if __name__ == "__main__":
    main()
