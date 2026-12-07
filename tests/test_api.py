"""Integration tests for the CardioDistill FastAPI inference backend."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)


def test_health_and_cases_endpoints() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert body["num_cases"] == 12

    cases_res = client.get("/api/cases")
    assert cases_res.status_code == 200
    cases = cases_res.json()["cases"]
    assert len(cases) == 12
    assert cases[0]["case_id"] == "CASE-01"


def test_analyze_curated_clean_and_noisy_emg() -> None:
    clean_res = client.post(
        "/api/analyze",
        json={"case_id": "CASE-03", "noise_type": "none", "snr_db": None},
    )
    assert clean_res.status_code == 200
    clean = clean_res.json()
    assert len(clean["lead1_clean"]) == 1000
    assert len(clean["lead1_noisy"]) == 1000
    assert len(clean["gradcam_1d"]) == 1000
    assert clean["probabilities"]["teacher_12l"] is not None
    assert clean["stability"]["cardiodistill_keep_pct"] == 100.0
    assert clean["latency_ms"]["student_kd_ms"] > 0.0
    assert 0.0 <= min(clean["gradcam_1d"]) <= max(clean["gradcam_1d"]) <= 1.0

    noisy_res = client.post(
        "/api/analyze",
        json={"case_id": "CASE-03", "noise_type": "emg", "snr_db": 10.0, "focus_class": "STTC"},
    )
    assert noisy_res.status_code == 200
    noisy = noisy_res.json()
    assert noisy["focus_class"] == "STTC"
    diff = np.abs(np.asarray(noisy["lead1_noisy"]) - np.asarray(noisy["lead1_clean"]))
    assert float(diff.mean()) > 0.05
    assert 0.0 <= noisy["stability"]["cardiodistill_keep_pct"] <= 100.0


def test_analyze_custom_1lead_and_validation() -> None:
    t = np.linspace(0.0, 5.0, 500)
    synth = np.sin(2.0 * np.pi * 1.2 * t) + 0.5 * np.exp(-((t % 0.85 - 0.3) ** 2) / 0.002)
    res = client.post(
        "/api/analyze",
        json={"signal_1lead": synth.tolist(), "noise_type": "baseline_wander", "snr_db": 15.0},
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["case_meta"]["is_custom"] is True
    assert payload["probabilities"]["teacher_12l"] is None
    assert payload["leads_12"] is None
    assert len(payload["lead1_noisy"]) == 1000

    bad = client.post("/api/analyze", json={"case_id": "CASE-01", "noise_type": "unknown_noise"})
    assert bad.status_code == 422


def test_metrics_endpoint() -> None:
    res = client.get("/api/metrics")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in {"completed", "in_progress"}
