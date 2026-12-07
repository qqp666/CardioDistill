"""Multi-label ECG evaluation metrics, calibration, and CPU latency benchmarking."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from cardiodistill import SUPERCLASSES


def compute_multilabel_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute 15-bin Expected Calibration Error over flattened multi-label probabilities."""
    probs = np.asarray(y_prob, dtype=np.float64).ravel()
    targets = np.asarray(y_true, dtype=np.float64).ravel()
    if probs.size == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(probs.size)
    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        if np.any(mask):
            bin_acc = float(targets[mask].mean())
            bin_conf = float(probs[mask].mean())
            ece += (float(mask.sum()) / total) * abs(bin_acc - bin_conf)
    return float(ece)


def find_optimal_thresholds(
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
) -> list[float]:
    """Grid-search per-class probability thresholds on validation fold maximizing F1."""
    y_true = np.asarray(y_true_val)
    y_prob = np.asarray(y_prob_val)
    grid = np.linspace(0.10, 0.90, 41)
    thresholds: list[float] = []
    for c in range(y_true.shape[1]):
        best_th = 0.5
        best_f1 = -1.0
        yc = y_true[:, c]
        pc = y_prob[:, c]
        if len(np.unique(yc)) < 2:
            thresholds.append(0.5)
            continue
        for th in grid:
            pred = (pc >= th).astype(np.int32)
            score = float(f1_score(yc, pred, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        thresholds.append(round(best_th, 4))
    return thresholds


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: list[float] | np.ndarray | None = None,
    class_names: tuple[str, ...] = SUPERCLASSES,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, F1, and ECE for 5-class multi-label ECG predictions."""
    yt = np.asarray(y_true, dtype=np.float32)
    yp = np.asarray(y_prob, dtype=np.float32)
    num_classes = yt.shape[1]

    if thresholds is None:
        th_arr = np.full(num_classes, 0.5, dtype=np.float32)
    else:
        th_arr = np.asarray(thresholds, dtype=np.float32)

    per_class_auroc: dict[str, float] = {}
    per_class_auprc: dict[str, float] = {}
    per_class_f1: dict[str, float] = {}

    for i in range(num_classes):
        name = class_names[i] if i < len(class_names) else f"class_{i}"
        yc = yt[:, i]
        pc = yp[:, i]
        if len(np.unique(yc)) >= 2:
            per_class_auroc[name] = float(roc_auc_score(yc, pc))
            per_class_auprc[name] = float(average_precision_score(yc, pc))
        else:
            per_class_auroc[name] = float("nan")
            per_class_auprc[name] = float("nan")
        pred_c = (pc >= th_arr[i]).astype(np.int32)
        per_class_f1[name] = float(f1_score(yc, pred_c, zero_division=0))

    valid_aurocs = [v for v in per_class_auroc.values() if not np.isnan(v)]
    valid_auprcs = [v for v in per_class_auprc.values() if not np.isnan(v)]

    return {
        "macro_auroc": float(np.mean(valid_aurocs)) if valid_aurocs else float("nan"),
        "macro_auprc": float(np.mean(valid_auprcs)) if valid_auprcs else float("nan"),
        "macro_f1": float(np.mean(list(per_class_f1.values()))),
        "ece": compute_multilabel_ece(yt, yp, n_bins=15),
        "per_class_auroc": per_class_auroc,
        "per_class_auprc": per_class_auprc,
        "per_class_f1": per_class_f1,
        "thresholds": [float(x) for x in th_arr],
    }


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Return total or trainable parameter count."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def benchmark_cpu_latency_ms(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 1, 1000),
    warmup: int = 10,
    runs: int = 50,
) -> float:
    """Measure single-sample CPU inference latency in milliseconds."""
    cpu_model = model.to("cpu").eval()
    dummy = torch.randn(*input_shape, dtype=torch.float32)
    for _ in range(warmup):
        _ = cpu_model(dummy)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = cpu_model(dummy)
    elapsed_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    return float(elapsed_ms)
