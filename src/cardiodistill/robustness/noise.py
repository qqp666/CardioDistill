"""Reproducible wearable physiological noise injection with exact SNR calibration."""

from __future__ import annotations

import numpy as np
from scipy import signal

NOISE_TYPES: tuple[str, ...] = (
    "none",
    "baseline_wander",
    "emg",
    "powerline_50hz",
    "combined",
)


def _generate_noise_1d(length: int, noise_type: str, fs: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(length, dtype=np.float64) / float(fs)

    if noise_type == "baseline_wander":
        f1 = float(rng.uniform(0.15, 0.25))
        f2 = float(rng.uniform(0.28, 0.38))
        p1 = float(rng.uniform(0.0, 2.0 * np.pi))
        p2 = float(rng.uniform(0.0, 2.0 * np.pi))
        return np.sin(2.0 * np.pi * f1 * t + p1) + 0.6 * np.sin(2.0 * np.pi * f2 * t + p2)

    if noise_type == "emg":
        raw_white = rng.normal(0.0, 1.0, size=length)
        nyq = 0.5 * fs
        low = min(20.0 / nyq, 0.90)
        high = min(45.0 / nyq, 0.98)
        sos = signal.butter(3, [low, high], btype="bandpass", output="sos")
        hf = signal.sosfiltfilt(sos, raw_white)
        # Add realistic burst muscle contraction envelope
        burst_center = float(rng.uniform(0.2, 0.8)) * length
        burst_width = float(rng.uniform(0.08, 0.22)) * length
        envelope = 0.4 + 1.2 * np.exp(-0.5 * ((np.arange(length) - burst_center) / max(burst_width, 1.0)) ** 2)
        return hf * envelope

    if noise_type == "powerline_50hz":
        # At fs=100 Hz, 50 Hz sits exactly on the Nyquist frequency where pure sin(pi*k + phi)
        # degenerates or vanishes at phi=0. We model realistic near-Nyquist 49.5-49.8 Hz and 48.5 Hz
        # modulated powerline grid interference to preserve non-trivial phase/amplitude stress at 100 Hz.
        p1 = float(rng.uniform(0.0, 2.0 * np.pi))
        p2 = float(rng.uniform(0.0, 2.0 * np.pi))
        f_main = float(rng.uniform(49.4, 49.8))
        f_side = 48.5
        amp_mod = 1.0 + 0.25 * np.sin(2.0 * np.pi * 0.4 * t + p2)
        return amp_mod * (np.sin(2.0 * np.pi * f_main * t + p1) + 0.35 * np.sin(2.0 * np.pi * f_side * t + p2))

    if noise_type == "combined":
        bw = _generate_noise_1d(length, "baseline_wander", fs, rng)
        emg = _generate_noise_1d(length, "emg", fs, rng)
        pl = _generate_noise_1d(length, "powerline_50hz", fs, rng)
        bw = bw / max(float(np.std(bw)), 1e-8)
        emg = emg / max(float(np.std(emg)), 1e-8)
        pl = pl / max(float(np.std(pl)), 1e-8)
        return 0.45 * bw + 0.35 * emg + 0.20 * pl

    raise ValueError(f"Unsupported noise_type '{noise_type}'. Choose from {NOISE_TYPES}.")


def inject_wearable_noise(
    ecg: np.ndarray,
    noise_type: str,
    snr_db: float | None,
    fs: int = 100,
    seed: int = 42,
) -> np.ndarray:
    """Inject calibrated physiological noise into ECG array of shape (L,), (C, L), or (N, C, L).

    Each channel is scaled so that ``10 * log10(var(signal) / var(noise)) == snr_db``.
    """
    arr = np.asarray(ecg, dtype=np.float32)
    if noise_type == "none" or snr_db is None:
        return arr.copy()
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"Unsupported noise_type '{noise_type}'. Choose from {NOISE_TYPES}.")

    orig_ndim = arr.ndim
    if orig_ndim == 1:
        work = arr[None, None, :]
    elif orig_ndim == 2:
        work = arr[None, :, :]
    elif orig_ndim == 3:
        work = arr
    else:
        raise ValueError(f"Expected 1D, 2D, or 3D array, got shape {arr.shape}")

    rng = np.random.default_rng(seed)
    n_samples, n_ch, length = work.shape
    out = work.astype(np.float64, copy=True)
    snr_linear_amp = 10.0 ** (float(snr_db) / 20.0)

    for i in range(n_samples):
        for c in range(n_ch):
            sig = out[i, c]
            sig_std = float(np.std(sig))
            if sig_std < 1e-8:
                continue
            noise = _generate_noise_1d(length, noise_type, fs, rng)
            noise = noise - float(np.mean(noise))
            noise_std = float(np.std(noise))
            if noise_std < 1e-8:
                continue
            target_noise_std = sig_std / snr_linear_amp
            out[i, c] = sig + noise * (target_noise_std / noise_std)

    res = out.astype(np.float32)
    if orig_ndim == 1:
        return res[0, 0]
    if orig_ndim == 2:
        return res[0]
    return res
