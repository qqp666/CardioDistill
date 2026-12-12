"""FastAPI inference and educational screening workbench backend for CardioDistill."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cardiodistill import LEAD_NAMES, SUPERCLASSES
from cardiodistill.data.ecg_io import extract_window_10s
from cardiodistill.data.ptbxl import normalize_ecg
from cardiodistill.explain.gradcam1d import GradCAM1DPlusPlus
from cardiodistill.explain.signal_metrics import analyze_ecg_signal
from cardiodistill.models.multiscale_resnet1d import MultiScaleSEResNet1D
from cardiodistill.robustness.noise import NOISE_TYPES, inject_wearable_noise

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
DEMO_CASES_PATH = REPO_ROOT / "demo_assets" / "cases.json"
SUMMARY_PATH = REPO_ROOT / "experiments" / "results" / "summary.json"
RUNS_DIR = REPO_ROOT / "experiments" / "results" / "runs"
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"

CLASS_LABEL_SHORT_CN: dict[str, str] = {
    "NORM": "正常窦性",
    "MI": "心肌梗死",
    "STTC": "ST/T 改变",
    "CD": "传导障碍",
    "HYP": "心室肥厚",
}

DISCLAIMER_TEXT = "教学科研演示平台 · 输出仅反映神经网络统计拟合特征，不构成任何临床诊断建议"


class AnalyzeRequest(BaseModel):
    case_id: str | None = Field(default=None, description="Curated Fold-10 case ID, e.g. CASE-01")
    signal_1lead: list[float] | None = Field(default=None, description="Custom single-lead ECG samples")
    signals_12lead: list[list[float]] | None = Field(default=None, description="Optional 12x1000 raw leads")
    noise_type: str = Field(default="none", description="Wearable artifact type")
    snr_db: float | None = Field(default=None, description="Target SNR in dB, or None for clean")
    focus_class: str | None = Field(default=None, description="Superclass code for 1D Grad-CAM++")
    seed: int = Field(default=42, description="Deterministic RNG seed for noise synthesis")
    custom_label: str | None = Field(default=None, description="Optional custom label for uploaded waveform")
    sampling_rate_hz: float | None = Field(default=None, description="Original sampling rate in Hz for custom input")
    start_sec: float = Field(default=0.0, description="Start offset in seconds for custom 10s window")


def _resolve_ckpt(canonical: Path, fallback: Path) -> Path:
    if canonical.exists():
        return canonical
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Checkpoint not found at {canonical} or {fallback}")


def _load_model(path: Path, device: torch.device) -> MultiScaleSEResNet1D:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = MultiScaleSEResNet1D(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _resample_1d(arr: np.ndarray, target_len: int = 1000) -> np.ndarray:
    if arr.size == target_len:
        return arr.astype(np.float32, copy=False)
    x_old = np.linspace(0.0, 1.0, num=arr.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
    return np.interp(x_new, x_old, arr.astype(np.float64)).astype(np.float32)


def _probs_dict(probs: np.ndarray) -> dict[str, float]:
    return {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(SUPERCLASSES)}


class RuntimeStore:
    def __init__(self) -> None:
        self.device: torch.device = torch.device("cpu")
        self.teacher: MultiScaleSEResNet1D | None = None
        self.baseline: MultiScaleSEResNet1D | None = None
        self.cardiodistill: MultiScaleSEResNet1D | None = None
        self.gradcam: GradCAM1DPlusPlus | None = None
        self.cases: list[dict[str, Any]] = []
        self.case_by_id: dict[str, dict[str, Any]] = {}
        self.lock = threading.Lock()
        self.loaded = False

    def load(self) -> None:
        dev_name = os.environ.get("CARDIODISTILL_DEVICE", "cpu").strip().lower()
        if dev_name == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        teacher_path = _resolve_ckpt(
            CHECKPOINTS_DIR / "teacher_12l.pt",
            CHECKPOINTS_DIR / "runs" / "teacher_12l_s42.pt",
        )
        base_path = _resolve_ckpt(
            CHECKPOINTS_DIR / "student_1l_baseline.pt",
            CHECKPOINTS_DIR / "runs" / "student_1l_base_s42.pt",
        )
        kd_path = _resolve_ckpt(
            CHECKPOINTS_DIR / "student_1l_cardiodistill.pt",
            CHECKPOINTS_DIR / "runs" / "cardiodistill_1l_s42.pt",
        )

        self.teacher = _load_model(teacher_path, self.device)
        self.baseline = _load_model(base_path, self.device)
        self.cardiodistill = _load_model(kd_path, self.device)
        self.gradcam = GradCAM1DPlusPlus(self.cardiodistill)

        if DEMO_CASES_PATH.exists():
            payload = json.loads(DEMO_CASES_PATH.read_text(encoding="utf-8"))
            self.cases = payload.get("cases", [])
            self.case_by_id = {c["case_id"]: c for c in self.cases}
        else:
            self.cases = []
            self.case_by_id = {}

        self.loaded = True


store = RuntimeStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.load()
    yield


app = FastAPI(
    title="CardioDistill Screening Workbench API",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_loaded() -> None:
    if not store.loaded:
        store.load()


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    _ensure_loaded()
    return {
        "status": "ok",
        "device": str(store.device),
        "models_loaded": bool(store.teacher and store.baseline and store.cardiodistill),
        "num_cases": len(store.cases),
        "summary_ready": SUMMARY_PATH.exists(),
    }


@app.get("/api/cases")
def get_cases() -> dict[str, Any]:
    _ensure_loaded()
    summaries: list[dict[str, Any]] = []
    for c in store.cases:
        gt = c.get("ground_truth", [])
        primary = gt[0] if gt else "NORM"
        summaries.append(
            {
                "case_id": c["case_id"],
                "ecg_id": c["ecg_id"],
                "title": c["title"],
                "age": c.get("age"),
                "sex": c.get("sex", "未知"),
                "ground_truth": gt,
                "primary_class": primary,
                "primary_label_cn": CLASS_LABEL_SHORT_CN.get(primary, primary),
                "scp_codes": c.get("scp_codes", {}),
                "sampling_rate_hz": c.get("sampling_rate_hz", 100),
                "lead_names": c.get("lead_names", list(LEAD_NAMES)),
            }
        )
    return {"cases": summaries, "disclaimer": DISCLAIMER_TEXT}


@app.post("/api/analyze")
def post_analyze(req: AnalyzeRequest) -> dict[str, Any]:
    _ensure_loaded()
    if req.noise_type not in NOISE_TYPES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported noise_type '{req.noise_type}'. Choose from {NOISE_TYPES}.",
        )
    if req.focus_class is not None and req.focus_class not in SUPERCLASSES:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported focus_class '{req.focus_class}'. Choose from {SUPERCLASSES}.",
        )

    assert store.baseline is not None and store.cardiodistill is not None and store.gradcam is not None

    case_meta: dict[str, Any]
    raw_12: np.ndarray | None = None
    norm_12: np.ndarray | None = None

    if req.case_id is not None:
        if req.case_id not in store.case_by_id:
            raise HTTPException(status_code=404, detail=f"Case '{req.case_id}' not found.")
        c = store.case_by_id[req.case_id]
        raw_12 = np.asarray(c["signals_12lead"], dtype=np.float32)
        norm_12 = normalize_ecg(raw_12)
        lead1_clean = norm_12[0].astype(np.float32, copy=True)
        gt = c.get("ground_truth", [])
        primary = gt[0] if gt else "NORM"
        case_meta = {
            "case_id": c["case_id"],
            "ecg_id": c["ecg_id"],
            "title": c["title"],
            "age": c.get("age"),
            "sex": c.get("sex", "未知"),
            "ground_truth": gt,
            "primary_class": primary,
            "primary_label_cn": CLASS_LABEL_SHORT_CN.get(primary, primary),
            "scp_codes": c.get("scp_codes", {}),
            "is_custom": False,
        }
    elif req.signals_12lead is not None:
        raw_12 = np.asarray(req.signals_12lead, dtype=np.float32)
        if raw_12.ndim != 2 or raw_12.shape[0] != 12 or raw_12.shape[1] < 200:
            raise HTTPException(status_code=422, detail="signals_12lead must have shape (12, >=200).")
        if req.sampling_rate_hz is not None and req.sampling_rate_hz > 0:
            raw_12 = np.stack(
                [extract_window_10s(ch, fs=req.sampling_rate_hz, start_sec=req.start_sec) for ch in raw_12],
                axis=0,
            )
        elif raw_12.shape[1] != 1000:
            raw_12 = np.stack([_resample_1d(ch, 1000) for ch in raw_12], axis=0)
        norm_12 = normalize_ecg(raw_12)
        lead1_clean = norm_12[0].astype(np.float32, copy=True)
        case_meta = {
            "case_id": "CUSTOM-12L",
            "ecg_id": None,
            "title": req.custom_label or "自定义 12 导联波形",
            "age": None,
            "sex": "未知",
            "ground_truth": [],
            "primary_class": "NORM",
            "primary_label_cn": "自定义上传",
            "scp_codes": {},
            "is_custom": True,
        }
    elif req.signal_1lead is not None:
        arr = np.asarray(req.signal_1lead, dtype=np.float32).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size < 200:
            raise HTTPException(status_code=422, detail="signal_1lead requires at least 200 finite samples.")
        if req.sampling_rate_hz is not None and req.sampling_rate_hz > 0:
            resampled = extract_window_10s(arr, fs=req.sampling_rate_hz, start_sec=req.start_sec)
        else:
            resampled = _resample_1d(arr, 1000)
        lead1_clean = normalize_ecg(resampled[None, :])[0]
        case_meta = {
            "case_id": "CUSTOM-1L",
            "ecg_id": None,
            "title": req.custom_label or "自定义单导联波形",
            "age": None,
            "sex": "未知",
            "ground_truth": [],
            "primary_class": "NORM",
            "primary_label_cn": "自定义上传",
            "scp_codes": {},
            "is_custom": True,
        }
    else:
        raise HTTPException(
            status_code=422,
            detail="Provide one of `case_id`, `signal_1lead`, or `signals_12lead`.",
        )

    is_noisy = req.noise_type != "none" and req.snr_db is not None
    if is_noisy:
        lead1_noisy = inject_wearable_noise(
            lead1_clean,
            noise_type=req.noise_type,
            snr_db=float(req.snr_db),  # type: ignore[arg-type]
            fs=100,
            seed=req.seed,
        )
        lead1_noisy_model = normalize_ecg(lead1_noisy[None, :])[0]
    else:
        lead1_noisy = lead1_clean.copy()
        lead1_noisy_model = lead1_clean

    with store.lock:
        t0 = time.perf_counter()
        with torch.no_grad():
            x_clean_1l = torch.from_numpy(lead1_clean[None, None, :]).to(store.device)
            p_base_clean = torch.sigmoid(store.baseline(x_clean_1l))[0].cpu().numpy()

            t_kd_clean_start = time.perf_counter()
            p_kd_clean = torch.sigmoid(store.cardiodistill(x_clean_1l))[0].cpu().numpy()
            t_kd_clean_ms = (time.perf_counter() - t_kd_clean_start) * 1000.0

            if is_noisy:
                x_noisy_1l = torch.from_numpy(lead1_noisy_model[None, None, :]).to(store.device)
                t_kd_start = time.perf_counter()
                p_kd_noisy = torch.sigmoid(store.cardiodistill(x_noisy_1l))[0].cpu().numpy()
                t_kd_ms = (time.perf_counter() - t_kd_start) * 1000.0
                p_base_noisy = torch.sigmoid(store.baseline(x_noisy_1l))[0].cpu().numpy()
            else:
                x_noisy_1l = x_clean_1l
                p_kd_noisy = p_kd_clean
                t_kd_ms = t_kd_clean_ms
                p_base_noisy = p_base_clean

            p_teacher: np.ndarray | None = None
            if norm_12 is not None and store.teacher is not None:
                x_12l = torch.from_numpy(norm_12[None, :, :]).to(store.device)
                p_teacher = torch.sigmoid(store.teacher(x_12l))[0].cpu().numpy()

        focus_cls = req.focus_class
        if focus_cls is None:
            gt_list = case_meta.get("ground_truth", [])
            if gt_list and gt_list[0] in SUPERCLASSES:
                focus_cls = gt_list[0]
            else:
                focus_cls = SUPERCLASSES[int(np.argmax(p_kd_noisy))]
        focus_idx = SUPERCLASSES.index(focus_cls)
        gradcam_1d = store.gradcam.compute(x_noisy_1l, class_idx=focus_idx)
        total_ms = (time.perf_counter() - t0) * 1000.0

    sig_metrics = analyze_ecg_signal(lead1_noisy.astype(np.float64), fs=100)

    if is_noisy:
        base_drift = float(np.mean(np.abs(p_base_noisy - p_base_clean)))
        kd_drift = float(np.mean(np.abs(p_kd_noisy - p_kd_clean)))
        base_keep = round(max(0.0, 100.0 * (1.0 - base_drift * 2.5)), 1)
        kd_keep = round(max(0.0, 100.0 * (1.0 - kd_drift * 2.5)), 1)
    else:
        base_drift = 0.0
        kd_drift = 0.0
        base_keep = 100.0
        kd_keep = 100.0

    leads_12_dict: dict[str, list[float]] | None = None
    if norm_12 is not None:
        leads_12_dict = {
            name: np.round(norm_12[i].astype(np.float32), 4).tolist()
            for i, name in enumerate(LEAD_NAMES)
        }

    return {
        "case_meta": case_meta,
        "noise_type": req.noise_type,
        "snr_db": req.snr_db if is_noisy else None,
        "lead1_clean": np.round(lead1_clean, 4).tolist(),
        "lead1_noisy": np.round(lead1_noisy, 4).tolist(),
        "leads_12": leads_12_dict,
        "probabilities": {
            "baseline_1l": _probs_dict(p_base_noisy),
            "baseline_1l_clean": _probs_dict(p_base_clean),
            "cardiodistill_1l": _probs_dict(p_kd_noisy),
            "cardiodistill_1l_clean": _probs_dict(p_kd_clean),
            "teacher_12l": _probs_dict(p_teacher) if p_teacher is not None else None,
        },
        "stability": {
            "baseline_keep_pct": base_keep,
            "cardiodistill_keep_pct": kd_keep,
            "baseline_l1_drift": round(base_drift, 4),
            "cardiodistill_l1_drift": round(kd_drift, 4),
        },
        "focus_class": focus_cls,
        "gradcam_1d": np.round(gradcam_1d, 4).tolist(),
        "signal_metrics": sig_metrics,
        "latency_ms": {
            "student_kd_ms": round(float(t_kd_ms), 2),
            "total_pipeline_ms": round(float(total_ms), 2),
            "device": str(store.device),
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    if SUMMARY_PATH.exists():
        data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        return {"status": "completed", "summary": data}

    runs: list[dict[str, Any]] = []
    if RUNS_DIR.is_dir():
        for p in sorted(RUNS_DIR.glob("*.json")):
            try:
                runs.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
    return {
        "status": "in_progress",
        "completed_runs": len(runs),
        "runs": runs,
    }


if (FRONTEND_DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")


@app.get("/")
def serve_index() -> Any:
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    return {
        "service": "CardioDistill API",
        "frontend_built": False,
        "docs": "/docs",
    }


@app.get("/{full_path:path}")
def serve_spa_fallback(full_path: str) -> Any:
    if full_path.startswith("api"):
        raise HTTPException(status_code=404, detail="API endpoint not found.")
    candidate = FRONTEND_DIST / full_path
    if candidate.is_file():
        return FileResponse(str(candidate))
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(str(index_file))
    raise HTTPException(status_code=404, detail="Frontend bundle not built yet.")
