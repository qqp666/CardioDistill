"""Export lightweight 1-lead CardioDistill & baseline students to self-contained ONNX,
verify exact logits & analytical 1D Grad-CAM++ parity against PyTorch, and build static web assets.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from cardiodistill import SUPERCLASSES
from cardiodistill.data.ptbxl import normalize_ecg
from cardiodistill.explain.gradcam1d import GradCAM1DPlusPlus
from cardiodistill.models.multiscale_resnet1d import MultiScaleSEResNet1D

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
ONNX_CKPT_DIR = CHECKPOINTS_DIR / "onnx"
DEMO_CASES_SRC = REPO_ROOT / "demo_assets" / "cases.json"
FRONTEND_PUBLIC = REPO_ROOT / "frontend" / "public"
FRONTEND_MODELS_DIR = FRONTEND_PUBLIC / "models"
FRONTEND_ORT_DIR = FRONTEND_PUBLIC / "ort"
ORT_DIST_DIR = REPO_ROOT / "frontend" / "node_modules" / "onnxruntime-web" / "dist"


class ONNXStudentWrapper(nn.Module):
    """ONNX-friendly wrapper returning (logits, stage4_map) with opset-17 reductions."""

    def __init__(self, backbone: MultiScaleSEResNet1D) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone.stem(x)
        h = self.backbone.stage1(h)
        h = self.backbone.stage2(h)
        h = self.backbone.stage3(h)
        stage4_map = self.backbone.stage4(h)

        avg_pool = stage4_map.mean(dim=-1)
        max_pool = stage4_map.amax(dim=-1)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        logits = self.backbone.classifier(pooled)
        return logits, stage4_map


def load_student_checkpoint(path: Path) -> MultiScaleSEResNet1D:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = MultiScaleSEResNet1D(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def analytical_gradcam1d_pp(
    stage4_map: np.ndarray,
    classifier_weight: np.ndarray,
    class_idx: int,
    target_len: int = 1000,
) -> np.ndarray:
    """Closed-form 1D Grad-CAM++ exact equivalent for global avg+max pooled Stage4 features.

    Args:
        stage4_map: Array of shape ``(C, T)`` or ``(1, C, T)``.
        classifier_weight: Linear head weights of shape ``(num_classes, 2 * C)``.
        class_idx: Target diagnostic superclass index.
        target_len: Output length matching input waveform (1000).
    """
    act = np.asarray(stage4_map, dtype=np.float64)
    if act.ndim == 3:
        act = act[0]
    channels, time_steps = act.shape
    w_row = np.asarray(classifier_weight, dtype=np.float64)[int(class_idx)]
    w_avg = w_row[:channels]
    w_max = w_row[channels : 2 * channels]

    grad = np.broadcast_to((w_avg / float(time_steps))[:, None], (channels, time_steps)).copy()
    argmax_idx = np.argmax(act, axis=1)
    grad[np.arange(channels), argmax_idx] += w_max

    grad2 = grad * grad
    grad3 = grad2 * grad
    denom = 2.0 * grad2 + np.sum(act * grad3, axis=1, keepdims=True) + 1e-8
    alpha = np.where(grad != 0.0, grad2 / denom, 0.0)
    weights = np.sum(alpha * np.maximum(grad, 0.0), axis=1, keepdims=True)
    cam = np.maximum(np.sum(weights * act, axis=0), 0.0)

    # Exact PyTorch F.interpolate(..., mode="linear", align_corners=False)
    scale = float(time_steps) / float(target_len)
    out = np.empty(target_len, dtype=np.float64)
    for i in range(target_len):
        rx = (i + 0.5) * scale - 0.5
        if rx <= 0.0:
            out[i] = cam[0]
        elif rx >= time_steps - 1:
            out[i] = cam[time_steps - 1]
        else:
            i0 = int(np.floor(rx))
            frac = rx - i0
            out[i] = (1.0 - frac) * cam[i0] + frac * cam[i0 + 1]

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    max_val = float(out.max())
    if max_val > 1e-8:
        out = out / max_val
    else:
        out = np.zeros_like(out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def export_single_onnx(ckpt_path: Path, out_path: Path) -> tuple[MultiScaleSEResNet1D, int]:
    model = load_student_checkpoint(ckpt_path)
    wrapper = ONNXStudentWrapper(model).eval()
    dummy = torch.randn(1, 1, 1000, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["ecg"],
        output_names=["logits", "stage4_map"],
        dynamo=False,
    )
    param_count = sum(p.numel() for p in model.parameters())
    return model, int(param_count)


def verify_onnx_and_gradcam(
    model: MultiScaleSEResNet1D,
    onnx_path: Path,
    check_gradcam: bool = True,
) -> dict[str, float]:
    rng = np.random.default_rng(2025)
    test_np = rng.normal(0.0, 1.0, size=(1, 1, 1000)).astype(np.float32)
    test_t = torch.from_numpy(test_np)

    with torch.no_grad():
        torch_logits, torch_feats = model(test_t, return_features=True)
        torch_logits_np = torch_logits.numpy()
        torch_stage4_np = torch_feats["stage4"].numpy()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits_np, ort_stage4_np = sess.run(None, {"ecg": test_np})

    max_logits_diff = float(np.max(np.abs(torch_logits_np - ort_logits_np)))
    max_stage4_diff = float(np.max(np.abs(torch_stage4_np - ort_stage4_np)))
    assert max_logits_diff < 1e-4, f"{onnx_path.name} logits diff too large: {max_logits_diff}"
    assert max_stage4_diff < 1e-4, f"{onnx_path.name} stage4 diff too large: {max_stage4_diff}"

    max_cam_diff = 0.0
    if check_gradcam:
        cam_tool = GradCAM1DPlusPlus(model)
        w = model.classifier.weight.detach().numpy()
        for cls_idx in range(len(SUPERCLASSES)):
            torch_cam = cam_tool.compute(test_t, class_idx=cls_idx)
            ana_cam = analytical_gradcam1d_pp(ort_stage4_np, w, class_idx=cls_idx, target_len=1000)
            diff = float(np.max(np.abs(torch_cam - ana_cam)))
            max_cam_diff = max(max_cam_diff, diff)
            assert diff < 1e-4, f"Analytical Grad-CAM++ class {cls_idx} diff too large: {diff}"

    return {
        "max_logits_diff": max_logits_diff,
        "max_stage4_diff": max_stage4_diff,
        "max_gradcam_diff": max_cam_diff,
    }


def build_offline_demo_cases(teacher_ckpt: Path, src_path: Path, dst_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(src_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = payload.get("cases", [])

    teacher = load_student_checkpoint(teacher_ckpt)
    with torch.no_grad():
        for case in cases:
            raw_12 = np.asarray(case["signals_12lead"], dtype=np.float32)
            norm_12 = normalize_ecg(raw_12)
            probs = torch.sigmoid(teacher(torch.from_numpy(norm_12[None, :, :])))[0].numpy()
            case["teacher_12l_probs"] = {
                cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(SUPERCLASSES)
            }

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(json.dumps({"cases": cases}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return cases


def build_sample_apple_watch_csv(cases: list[dict[str, Any]], dst_path: Path) -> None:
    """Create a realistic 30-second 512 Hz Apple Health ECG CSV derived from anonymized CASE-03."""
    target = next((c for c in cases if c.get("case_id") == "CASE-03"), cases[0])
    lead1_100hz = np.asarray(target["signals_12lead"][0], dtype=np.float64)
    lead1_norm = normalize_ecg(lead1_100hz[None, :])[0].astype(np.float64)

    # Crossfade 20 samples at the boundary to form a smooth 30s 100 Hz trace, then upsample to 512 Hz.
    fade = 20
    alpha = np.linspace(0.0, 1.0, fade)
    tail = lead1_norm[-fade:]
    head = lead1_norm[:fade]
    blend = tail * (1.0 - alpha) + head * alpha
    core = lead1_norm[fade:-fade]
    loop_30s_100hz = np.concatenate([head, core, blend, core, blend, core, tail])[:3000]

    n_512 = 30 * 512
    x_old = np.linspace(0.0, 30.0, num=loop_30s_100hz.size, endpoint=False)
    x_new = np.linspace(0.0, 30.0, num=n_512, endpoint=False)
    # Realistic wearable microvolt amplitude (~320 uV per normalized unit)
    uv_512 = np.interp(x_new, x_old, loop_30s_100hz) * 320.0

    lines = [
        "Name,PTB-XL Fold-10 Demo (Anonymized CASE-03)",
        "Date of Birth,1952-01-01",
        "Recorded Date,2026-12-01 09:30:00 +0800",
        "Classification,Demo Recording (Non-Diagnostic)",
        "Symptoms,",
        "Software Version,watchOS 11.2 Demo Export",
        "Device,Apple Watch Demo Reference",
        "Sample Rate,512 hertz",
        "Lead,Lead I",
        "Unit,µV",
        "",
    ]
    lines.extend(f"{val:.3f}" for val in uv_512)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_ort_wasm_assets(src_dir: Path, dst_dir: Path) -> list[str]:
    if not src_dir.is_dir():
        raise FileNotFoundError(f"onnxruntime-web dist folder missing: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for pattern in ("ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"):
        for item in sorted(src_dir.glob(pattern)):
            shutil.copy2(item, dst_dir / item.name)
            copied.append(item.name)
    if not copied:
        raise RuntimeError(f"No ORT WASM/MJS runtime files found in {src_dir}")
    return copied


def main() -> None:
    kd_ckpt = CHECKPOINTS_DIR / "student_1l_cardiodistill.pt"
    base_ckpt = CHECKPOINTS_DIR / "student_1l_baseline.pt"
    teacher_ckpt = CHECKPOINTS_DIR / "teacher_12l.pt"

    kd_onnx = ONNX_CKPT_DIR / "student_1l_cardiodistill.onnx"
    base_onnx = ONNX_CKPT_DIR / "student_1l_baseline.onnx"

    kd_model, kd_params = export_single_onnx(kd_ckpt, kd_onnx)
    base_model, base_params = export_single_onnx(base_ckpt, base_onnx)

    kd_stats = verify_onnx_and_gradcam(kd_model, kd_onnx, check_gradcam=True)
    base_stats = verify_onnx_and_gradcam(base_model, base_onnx, check_gradcam=False)

    FRONTEND_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(kd_onnx, FRONTEND_MODELS_DIR / kd_onnx.name)
    shutil.copy2(base_onnx, FRONTEND_MODELS_DIR / base_onnx.name)

    w_np = np.round(kd_model.classifier.weight.detach().numpy(), 8)
    meta = {
        "superclasses": list(SUPERCLASSES),
        "input_length": 1000,
        "sampling_rate_hz": 100,
        "cardiodistill_params": kd_params,
        "baseline_params": base_params,
        "cardiodistill_classifier_weight": w_np.tolist(),
    }
    meta_text = json.dumps(meta, separators=(",", ":"))
    (ONNX_CKPT_DIR / "model_meta.json").write_text(meta_text, encoding="utf-8")
    (FRONTEND_MODELS_DIR / "model_meta.json").write_text(meta_text, encoding="utf-8")

    cases = build_offline_demo_cases(teacher_ckpt, DEMO_CASES_SRC, FRONTEND_PUBLIC / "demo_cases.json")
    build_sample_apple_watch_csv(cases, FRONTEND_PUBLIC / "sample_apple_watch_ecg.csv")
    ort_files = copy_ort_wasm_assets(ORT_DIST_DIR, FRONTEND_ORT_DIR)

    print("ONNX export complete:")
    print(f"  CardioDistill ONNX: {kd_onnx.stat().st_size / 1024:.1f} KB | {kd_stats}")
    print(f"  Baseline ONNX:      {base_onnx.stat().st_size / 1024:.1f} KB | {base_stats}")
    print(f"  Demo cases offline: {len(cases)} cases -> {FRONTEND_PUBLIC / 'demo_cases.json'}")
    print(f"  Sample Watch CSV:   {(FRONTEND_PUBLIC / 'sample_apple_watch_ecg.csv').stat().st_size / 1024:.1f} KB")
    print(f"  ORT WASM runtime:   {len(ort_files)} files copied to {FRONTEND_ORT_DIR}")


if __name__ == "__main__":
    main()
