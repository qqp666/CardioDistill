"""Core unit tests for CardioDistill models, distillation, explainability, and noise."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cardiodistill.data.ptbxl import normalize_ecg, verify_patient_splits
from cardiodistill.explain.gradcam1d import GradCAM1DPlusPlus
from cardiodistill.explain.signal_metrics import analyze_ecg_signal
from cardiodistill.models.multiscale_resnet1d import FeatureProjector, MultiScaleSEResNet1D
from cardiodistill.robustness.noise import NOISE_TYPES, inject_wearable_noise
from cardiodistill.training.distillation import ConfidenceGatedDualKDLoss
from cardiodistill.training.metrics import compute_multilabel_metrics


def _make_synthetic_ecg(bpm: float = 72.0, fs: int = 100, duration_s: int = 10) -> np.ndarray:
    n = fs * duration_s
    t = np.arange(n, dtype=np.float64) / float(fs)
    sig = 0.03 * np.sin(2.0 * np.pi * 0.25 * t)
    rr_s = 60.0 / bpm
    beat_times = np.arange(0.35, duration_s - 0.2, rr_s)
    for bt in beat_times:
        # Sharp QRS peak + gentle T wave
        sig += 1.2 * np.exp(-0.5 * ((t - bt) / 0.016) ** 2)
        sig -= 0.25 * np.exp(-0.5 * ((t - (bt - 0.03)) / 0.012) ** 2)
        sig += 0.30 * np.exp(-0.5 * ((t - (bt + 0.22)) / 0.045) ** 2)
    return sig.astype(np.float32)


def test_models_and_projector_shapes() -> None:
    teacher = MultiScaleSEResNet1D(in_channels=12, num_classes=5, base_channels=64)
    student = MultiScaleSEResNet1D(in_channels=1, num_classes=5, base_channels=32)
    projector = FeatureProjector(student.feature_dim, teacher.feature_dim)

    x12 = torch.randn(4, 12, 1000)
    x1 = torch.randn(4, 1, 1000)

    t_logits, t_feats = teacher(x12, return_features=True)
    s_logits, s_feats = student(x1, return_features=True)
    proj = projector(s_feats["feat"])

    assert t_logits.shape == (4, 5)
    assert s_logits.shape == (4, 5)
    assert t_feats["feat"].shape == (4, 1024)
    assert s_feats["feat"].shape == (4, 512)
    assert proj.shape == (4, 1024)


@pytest.mark.parametrize("use_gate", [True, False])
def test_dual_kd_loss_backward(use_gate: bool) -> None:
    student = MultiScaleSEResNet1D(in_channels=1, num_classes=5, base_channels=32)
    teacher = MultiScaleSEResNet1D(in_channels=12, num_classes=5, base_channels=64).eval()
    projector = FeatureProjector(student.feature_dim, teacher.feature_dim)
    loss_fn = ConfidenceGatedDualKDLoss(
        temperature=2.0,
        lambda_resp=1.0,
        lambda_feat=0.5,
        use_confidence_gate=use_gate,
    )

    x12 = torch.randn(4, 12, 1000)
    x1 = x12[:, :1, :]
    y = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [0, 1, 1, 0, 0],
            [0, 0, 1, 1, 0],
            [0, 1, 0, 0, 1],
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        t_logits, t_feats = teacher(x12, return_features=True)

    s_logits, s_feats = student(x1, return_features=True)
    proj_s = projector(s_feats["feat"])
    loss, stats = loss_fn(s_logits, y, t_logits, proj_s, t_feats["feat"])

    assert torch.isfinite(loss)
    assert 0.2 <= stats["gate_mean"] <= 1.0
    loss.backward()

    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())
    assert has_grad


def test_gradcam1d_output_range_and_no_nan() -> None:
    student = MultiScaleSEResNet1D(in_channels=1, num_classes=5, base_channels=32).eval()
    cam = GradCAM1DPlusPlus(student)
    x1 = torch.randn(1, 1, 1000)
    heatmap = cam.compute(x1, class_idx=1)

    assert heatmap.shape == (1000,)
    assert np.all(np.isfinite(heatmap))
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0


def test_signal_metrics_heart_rate_accuracy() -> None:
    sig = _make_synthetic_ecg(bpm=72.0, fs=100, duration_s=10)
    res = analyze_ecg_signal(sig, fs=100)
    assert len(res["r_peaks"]) >= 10
    assert abs(res["heart_rate_bpm"] - 72.0) <= 3.0
    assert res["signal_quality"] in {"good", "moderate"}


@pytest.mark.parametrize("noise_type", [nt for nt in NOISE_TYPES if nt != "none"])
@pytest.mark.parametrize("target_snr", [20.0, 10.0, 5.0])
def test_wearable_noise_snr_calibration(noise_type: str, target_snr: float) -> None:
    sig = _make_synthetic_ecg(bpm=72.0, fs=100, duration_s=10)
    clean_2d = np.stack([sig, sig * 0.8], axis=0)
    noisy = inject_wearable_noise(clean_2d, noise_type=noise_type, snr_db=target_snr, fs=100, seed=123)
    assert noisy.shape == clean_2d.shape
    noise_only = noisy - clean_2d
    for ch in range(clean_2d.shape[0]):
        actual_snr = 10.0 * np.log10(np.var(clean_2d[ch]) / np.var(noise_only[ch]))
        assert abs(actual_snr - target_snr) <= 0.2


def test_metrics_normalize_and_patient_split_guard() -> None:
    raw = np.random.randn(12, 1000).astype(np.float32) * 5.0 + 10.0
    normed = normalize_ecg(raw, clip_std=10.0)
    assert normed.shape == (12, 1000)
    assert np.all(np.abs(normed) <= 10.0)

    pids = np.array([1, 1, 2, 3, 4, 5])
    folds = np.array([1, 2, 8, 9, 10, 10])
    summary = verify_patient_splits(pids, folds)
    assert summary["train_records"] == 3
    assert summary["val_records"] == 1
    assert summary["test_records"] == 2

    leaked_pids = np.array([1, 2, 1, 4])
    leaked_folds = np.array([1, 8, 9, 10])
    with pytest.raises(AssertionError):
        verify_patient_splits(leaked_pids, leaked_folds)

    y_true = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1]], dtype=np.float32)
    y_prob = np.array(
        [
            [0.9, 0.1, 0.1, 0.1, 0.1],
            [0.1, 0.85, 0.2, 0.1, 0.1],
            [0.1, 0.2, 0.8, 0.75, 0.1],
            [0.1, 0.1, 0.2, 0.1, 0.9],
        ],
        dtype=np.float32,
    )
    m = compute_multilabel_metrics(y_true, y_prob)
    assert m["macro_auroc"] > 0.95
    assert 0.0 <= m["ece"] <= 1.0
