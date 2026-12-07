"""Physiological ECG signal analysis: R-peak detection, heart rate, HRV, and quality."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal


def analyze_ecg_signal(lead1: np.ndarray, fs: int = 100) -> dict[str, Any]:
    """Detect R-peaks and compute heart rate, RR interval, SDNN, RMSSD, and signal quality."""
    raw = np.asarray(lead1, dtype=np.float64).ravel()
    n = raw.size
    if n < fs * 2:
        raise ValueError(f"ECG signal too short ({n} samples) for physiological analysis.")

    centered = raw - np.median(raw)
    std_val = float(np.std(centered))
    if std_val < 1e-6:
        return {
            "r_peaks": [],
            "heart_rate_bpm": 0.0,
            "rr_mean_ms": 0.0,
            "sdnn_ms": 0.0,
            "rmssd_ms": 0.0,
            "signal_quality": "poor",
            "estimated_snr_db": 0.0,
        }

    nyq = 0.5 * fs
    low = min(5.0 / nyq, 0.95)
    high = min(15.0 / nyq, 0.98)
    sos = signal.butter(3, [low, high], btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, centered)

    diff = np.diff(filtered, prepend=filtered[0])
    squared = diff ** 2
    win = max(int(round(0.15 * fs)), 3)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    mwa = np.convolve(squared, kernel, mode="same")

    min_dist = max(int(round(0.32 * fs)), 1)
    prom_thresh = max(0.30 * float(np.percentile(mwa, 98)), 1e-8)
    height_thresh = max(0.25 * float(np.percentile(mwa, 98)), 1e-8)
    peaks, _ = signal.find_peaks(mwa, distance=min_dist, height=height_thresh, prominence=prom_thresh * 0.5)

    search_rad = max(int(round(0.08 * fs)), 4)
    refined_peaks: list[int] = []
    for p in peaks:
        left = max(0, int(p) - search_rad)
        right = min(n, int(p) + search_rad + 1)
        local_idx = left + int(np.argmax(np.abs(centered[left:right])))
        if not refined_peaks or (local_idx - refined_peaks[-1]) >= min_dist:
            refined_peaks.append(local_idx)

    if len(refined_peaks) >= 2:
        rr_samples = np.diff(np.asarray(refined_peaks, dtype=np.float64))
        rr_ms = (rr_samples / float(fs)) * 1000.0
        # Filter extreme non-physiological RR artifacts when computing HR/HRV
        valid_rr = rr_ms[(rr_ms >= 280.0) & (rr_ms <= 2200.0)]
        if valid_rr.size == 0:
            valid_rr = rr_ms
        rr_mean = float(np.mean(valid_rr))
        hr_bpm = float(60000.0 / rr_mean) if rr_mean > 0 else 0.0
        sdnn = float(np.std(valid_rr, ddof=1)) if valid_rr.size >= 2 else 0.0
        rmssd = float(np.sqrt(np.mean(np.diff(valid_rr) ** 2))) if valid_rr.size >= 2 else 0.0
    else:
        rr_mean = 0.0
        hr_bpm = 0.0
        sdnn = 0.0
        rmssd = 0.0

    # Heuristic signal quality check via in-band QRS energy vs baseline & high-freq residual
    sos_clean = signal.butter(3, [min(0.67 / nyq, 0.9), min(35.0 / nyq, 0.98)], btype="bandpass", output="sos")
    in_band = signal.sosfiltfilt(sos_clean, centered)
    residual = centered - in_band
    snr_est = 10.0 * np.log10((np.var(in_band) + 1e-8) / (np.var(residual) + 1e-8))

    if len(refined_peaks) >= 4 and snr_est >= 8.0 and 35.0 <= hr_bpm <= 190.0:
        quality = "good"
    elif len(refined_peaks) >= 2 and snr_est >= 3.0:
        quality = "moderate"
    else:
        quality = "poor"

    return {
        "r_peaks": refined_peaks,
        "heart_rate_bpm": round(hr_bpm, 1),
        "rr_mean_ms": round(rr_mean, 1),
        "sdnn_ms": round(sdnn, 1),
        "rmssd_ms": round(rmssd, 1),
        "signal_quality": quality,
        "estimated_snr_db": round(float(snr_est), 2),
    }
