"""Tests for ONNX inference parity, analytical 1D Grad-CAM++, Apple Health ECG parsing, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from cardiodistill import SUPERCLASSES
from cardiodistill.cli import main as cli_main
from cardiodistill.data.ecg_io import extract_window_10s, parse_ecg_csv_text
from cardiodistill.explain.gradcam1d import GradCAM1DPlusPlus, analytical_gradcam1d_pp
from cardiodistill.explain.signal_metrics import analyze_ecg_signal
from cardiodistill.models.multiscale_resnet1d import MultiScaleSEResNet1D

REPO_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = REPO_ROOT / "checkpoints"
ONNX_DIR = CKPT_DIR / "onnx"
SAMPLE_AW_CSV = REPO_ROOT / "frontend" / "public" / "sample_apple_watch_ecg.csv"


def _load_torch_student(ckpt_path: Path) -> MultiScaleSEResNet1D:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = MultiScaleSEResNet1D(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def test_onnx_logits_and_analytical_gradcam_parity() -> None:
    rng = np.random.default_rng(7)
    x_np = rng.normal(0.0, 1.0, size=(1, 1, 1000)).astype(np.float32)
    x_t = torch.from_numpy(x_np)

    for ckpt_name, onnx_name, check_cam in (
        ("student_1l_cardiodistill.pt", "student_1l_cardiodistill.onnx", True),
        ("student_1l_baseline.pt", "student_1l_baseline.onnx", False),
    ):
        model = _load_torch_student(CKPT_DIR / ckpt_name)
        onnx_path = ONNX_DIR / onnx_name
        assert onnx_path.is_file(), f"Missing ONNX file: {onnx_path}"

        with torch.no_grad():
            t_logits = model(x_t).numpy()

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        o_logits, o_stage4 = sess.run(None, {"ecg": x_np})
        assert float(np.max(np.abs(t_logits - o_logits))) < 1e-4

        if check_cam:
            meta = json.loads((ONNX_DIR / "model_meta.json").read_text(encoding="utf-8"))
            w = np.asarray(meta["cardiodistill_classifier_weight"], dtype=np.float64)
            cam_torch = GradCAM1DPlusPlus(model)
            for cls_idx in range(len(SUPERCLASSES)):
                ref_cam = cam_torch.compute(x_t, class_idx=cls_idx)
                ana_cam = analytical_gradcam1d_pp(o_stage4, w, class_idx=cls_idx, target_len=1000)
                assert float(np.max(np.abs(ref_cam - ana_cam))) < 5e-4


def test_parse_apple_watch_and_generic_csvs() -> None:
    assert SAMPLE_AW_CSV.is_file()
    parsed = parse_ecg_csv_text(SAMPLE_AW_CSV.read_text(encoding="utf-8"))
    assert parsed.format_name == "apple_health"
    assert abs(parsed.sampling_rate_hz - 512.0) < 0.5
    assert abs(parsed.duration_sec - 30.0) < 0.2

    win = extract_window_10s(parsed.samples, fs=parsed.sampling_rate_hz, start_sec=5.0)
    assert win.shape == (1000,)
    metrics = analyze_ecg_signal(win.astype(np.float64), fs=100)
    assert 35.0 <= metrics["heart_rate_bpm"] <= 190.0

    # Chinese Apple Health header + European comma decimals
    cn_lines = [
        "姓名,测试用户",
        "分类,窦性心律",
        "采样率,512 赫兹",
        "导联,I",
        "单位,µV",
        "",
    ]
    t = np.arange(1536, dtype=np.float64) / 512.0
    sig = 250.0 * np.sin(2.0 * np.pi * 1.2 * t)
    cn_lines.extend(f"{v:.3f}".replace(".", ",") for v in sig)
    parsed_cn = parse_ecg_csv_text("\n".join(cn_lines))
    assert parsed_cn.format_name == "apple_health"
    assert parsed_cn.sampling_rate_hz == 512.0
    assert parsed_cn.samples.size == 1536

    # 2-column (time_sec, mv) at 250 Hz: timestamp must not pollute waveform samples
    ts_lines = ["time_sec,ecg_mv"]
    t2 = np.arange(1000, dtype=np.float64) * 0.004
    v2 = np.sin(2.0 * np.pi * 1.1 * t2)
    for ti, vi in zip(t2, v2):
        ts_lines.append(f"{ti:.6f},{vi:.6f}")
    parsed_ts = parse_ecg_csv_text("\n".join(ts_lines))
    assert parsed_ts.format_name == "csv_timeseries"
    assert abs(parsed_ts.sampling_rate_hz - 250.0) < 0.5
    assert parsed_ts.samples.size == 1000
    assert float(np.max(np.abs(parsed_ts.samples - v2.astype(np.float32)))) < 1e-4


def test_cli_predict_onnx_json(capsys) -> None:
    rc = cli_main(["predict", str(SAMPLE_AW_CSV), "--engine", "onnx", "--start-sec", "2.0", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["engine"] == "onnx"
    assert set(data["probabilities"].keys()) == set(SUPERCLASSES)
    assert data["signal_metrics"]["heart_rate_bpm"] > 0.0
    assert "NOT for clinical diagnosis" in data["disclaimer"]
