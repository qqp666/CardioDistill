"""Command-line interface for local single-lead ECG screening via ONNX or PyTorch."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cardiodistill import SUPERCLASSES, SUPERCLASS_CN
from cardiodistill.data.ecg_io import extract_window_10s, load_ecg_file
from cardiodistill.data.ptbxl import normalize_ecg
from cardiodistill.explain.gradcam1d import GradCAM1DPlusPlus, analytical_gradcam1d_pp
from cardiodistill.explain.signal_metrics import analyze_ecg_signal

DISCLAIMER_CLI = "Research & educational screening tool only — NOT for clinical diagnosis."


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _top_attention_windows(cam_1d: np.ndarray, fs: float = 100.0, top_k: int = 3) -> list[dict[str, float]]:
    """Extract contiguous top-attention intervals where 1D Grad-CAM++ >= 0.6."""
    arr = np.asarray(cam_1d, dtype=np.float32)
    mask = arr >= 0.6
    intervals: list[tuple[int, int, float]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            intervals.append((start, i - 1, float(arr[start:i].max())))
            start = None
    if start is not None:
        intervals.append((start, len(arr) - 1, float(arr[start:].max())))

    intervals.sort(key=lambda item: item[2], reverse=True)
    return [
        {
            "start_sec": round(s / fs, 2),
            "end_sec": round(e / fs, 2),
            "peak_salience": round(pk, 3),
        }
        for s, e, pk in intervals[:top_k]
    ]


def run_predict(args: argparse.Namespace) -> dict[str, Any]:
    channel_arg: int | str | None = args.channel
    if isinstance(channel_arg, str) and channel_arg.isdigit():
        channel_arg = int(channel_arg)

    default_fs = float(args.fs) if args.fs is not None else 100.0
    parsed = load_ecg_file(args.file, channel=channel_arg, default_fs=default_fs)
    eff_fs = float(args.fs) if args.fs is not None else parsed.sampling_rate_hz

    window_10s = extract_window_10s(parsed.samples, fs=eff_fs, start_sec=float(args.start_sec))
    norm_1l = normalize_ecg(window_10s[None, :])[0]  # (1000,)

    root = _repo_root()
    onnx_path = root / "checkpoints" / "onnx" / "student_1l_cardiodistill.onnx"
    meta_path = root / "checkpoints" / "onnx" / "model_meta.json"
    ckpt_path = root / "checkpoints" / "student_1l_cardiodistill.pt"

    engine = args.engine
    if engine == "auto":
        engine = "onnx" if (onnx_path.exists() and meta_path.exists()) else "torch"

    t0 = time.perf_counter()
    if engine == "onnx":
        import onnxruntime as ort

        if not onnx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"ONNX assets not found at {onnx_path}. Run `python scripts/export_onnx.py` first or pass --engine torch."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        w = np.asarray(meta["cardiodistill_classifier_weight"], dtype=np.float64)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        logits, stage4 = sess.run(None, {"ecg": norm_1l[None, None, :].astype(np.float32)})
        probs = 1.0 / (1.0 + np.exp(-logits[0].astype(np.float64)))
        focus_cls = args.focus_class or SUPERCLASSES[int(np.argmax(probs))]
        focus_idx = SUPERCLASSES.index(focus_cls)
        cam_1d = analytical_gradcam1d_pp(stage4, w, class_idx=focus_idx, target_len=1000)
    elif engine == "torch":
        import torch

        from cardiodistill.models.multiscale_resnet1d import MultiScaleSEResNet1D

        if not ckpt_path.exists():
            raise FileNotFoundError(f"PyTorch checkpoint not found at {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = MultiScaleSEResNet1D(
            in_channels=int(ckpt["in_channels"]),
            num_classes=int(ckpt["num_classes"]),
            base_channels=int(ckpt["base_channels"]),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        x_t = torch.from_numpy(norm_1l[None, None, :].astype(np.float32))
        with torch.no_grad():
            probs = torch.sigmoid(model(x_t))[0].numpy()
        focus_cls = args.focus_class or SUPERCLASSES[int(np.argmax(probs))]
        focus_idx = SUPERCLASSES.index(focus_cls)
        cam_1d = GradCAM1DPlusPlus(model).compute(x_t, class_idx=focus_idx)
    else:
        raise ValueError(f"Unsupported engine '{engine}'.")
    latency_ms = (time.perf_counter() - t0) * 1000.0

    sig_metrics = analyze_ecg_signal(norm_1l.astype(np.float64), fs=100)
    prob_map = {cls: round(float(probs[i]), 4) for i, cls in enumerate(SUPERCLASSES)}
    top_windows = _top_attention_windows(cam_1d, fs=100.0, top_k=3)

    return {
        "file": str(Path(args.file)),
        "format": parsed.format_name,
        "engine": engine,
        "sampling_rate_hz": round(eff_fs, 2),
        "duration_sec": round(parsed.duration_sec, 2),
        "window_start_sec": round(float(args.start_sec), 2),
        "selected_channel": parsed.channel_names[parsed.selected_channel] if parsed.channel_names else "Lead I",
        "metadata": parsed.metadata,
        "probabilities": prob_map,
        "focus_class": focus_cls,
        "signal_metrics": sig_metrics,
        "top_attention_windows": top_windows,
        "latency_ms": round(latency_ms, 2),
        "disclaimer": DISCLAIMER_CLI,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cardiodistill",
        description="CardioDistill lightweight single-lead ECG screening & attribution CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pred = sub.add_parser("predict", help="Screen a single-lead or multi-lead ECG file.")
    p_pred.add_argument("file", help="Path to ECG file (.csv, .txt, .tsv, .json, or WFDB .hea)")
    p_pred.add_argument("--fs", type=float, default=None, help="Override detected sampling rate in Hz")
    p_pred.add_argument("--start-sec", type=float, default=0.0, help="Start offset in seconds for 10s window")
    p_pred.add_argument("--channel", type=str, default=None, help="Channel name or 0-based index")
    p_pred.add_argument(
        "--engine",
        choices=("auto", "onnx", "torch"),
        default="auto",
        help="Inference backend (default: auto, prefers ONNX)",
    )
    p_pred.add_argument(
        "--focus-class",
        choices=SUPERCLASSES,
        default=None,
        help="Target superclass for 1D Grad-CAM++ attribution",
    )
    p_pred.add_argument("--json", action="store_true", help="Output structured JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "predict":
        result = run_predict(args)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            sm = result["signal_metrics"]
            print(f"CardioDistill Screening Report ({result['engine'].upper()} · {result['latency_ms']} ms)")
            print(
                f"File: {result['file']} | Format: {result['format']} | "
                f"fs={result['sampling_rate_hz']} Hz | Duration={result['duration_sec']}s | "
                f"Window={result['window_start_sec']}s..{result['window_start_sec'] + 10.0:.1f}s"
            )
            print(
                f"Physiology: HR={sm['heart_rate_bpm']} BPM | RR={sm['rr_mean_ms']} ms | "
                f"SDNN={sm['sdnn_ms']} ms | Quality={sm['signal_quality']} (SNR~{sm['estimated_snr_db']} dB)"
            )
            print("Superclass Probabilities:")
            for cls in SUPERCLASSES:
                pct = result["probabilities"][cls] * 100.0
                marker = " <-- Focus" if cls == result["focus_class"] else ""
                print(f"  {SUPERCLASS_CN[cls]:<18} {pct:5.1f}%{marker}")
            if result["top_attention_windows"]:
                spans = ", ".join(
                    f"[{w['start_sec']:.2f}s-{w['end_sec']:.2f}s peak={w['peak_salience']:.2f}]"
                    for w in result["top_attention_windows"]
                )
                print(f"1D Grad-CAM++ Top Windows ({result['focus_class']}): {spans}")
            print(f"Disclaimer: {result['disclaimer']}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
