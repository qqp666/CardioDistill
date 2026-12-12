"""Shared ECG file parsing (Apple Health CSV, generic CSV/TXT/JSON, WFDB) and window extraction."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cardiodistill import LEAD_NAMES

APPLE_META_KEYS: dict[str, str] = {
    "name": "name",
    "姓名": "name",
    "date of birth": "dob",
    "出生日期": "dob",
    "recorded date": "recorded_date",
    "记录日期": "recorded_date",
    "classification": "classification",
    "分类": "classification",
    "symptoms": "symptoms",
    "症状": "symptoms",
    "software version": "software_version",
    "软件版本": "software_version",
    "device": "device",
    "设备": "device",
    "sample rate": "sample_rate",
    "采样率": "sample_rate",
    "lead": "lead",
    "导联": "lead",
    "unit": "unit",
    "单位": "unit",
}


@dataclass
class ParsedECG:
    samples: np.ndarray
    leads_12: np.ndarray | None
    sampling_rate_hz: float
    duration_sec: float
    format_name: str
    metadata: dict[str, str] = field(default_factory=dict)
    channel_names: list[str] = field(default_factory=list)
    selected_channel: int = 0


def _try_float(token: str, allow_eu_comma: bool = False) -> float | None:
    s = token.strip().strip('"').strip("'")
    if not s:
        return None
    try:
        v = float(s)
        return v if np.isfinite(v) else None
    except ValueError:
        if allow_eu_comma and re.fullmatch(r"[+-]?\d+,\d+", s):
            try:
                v = float(s.replace(",", "."))
                return v if np.isfinite(v) else None
            except ValueError:
                return None
        return None


def _parse_sample_rate(raw: str, fallback: float = 512.0) -> float:
    cleaned = raw.strip().replace(",", ".")
    m = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    if m:
        val = float(m.group(1))
        if 10.0 <= val <= 10000.0:
            return val
    return fallback


def _detect_delimiter(lines: list[str]) -> str:
    sample = "\n".join(lines[:30])
    counts = {
        ",": sample.count(","),
        ";": sample.count(";"),
        "\t": sample.count("\t"),
    }
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] > 0 else ","


def parse_ecg_csv_text(
    text: str,
    channel: int | str | None = None,
    default_fs: float = 100.0,
) -> ParsedECG:
    """Parse Apple Watch / Apple Health ECG CSV or generic single/multi-column CSV/TXT."""
    raw_lines = [ln.strip() for ln in text.lstrip("\ufeff").splitlines()]
    non_empty = [ln for ln in raw_lines if ln]
    if not non_empty:
        raise ValueError("Empty ECG file.")

    # 1) Parse Apple Health / Apple Watch key-value header block if present
    metadata: dict[str, str] = {}
    apple_hits = 0
    data_start_line = 0
    for idx, line in enumerate(raw_lines[:35]):
        if not line:
            if apple_hits > 0:
                data_start_line = idx + 1
                break
            continue
        sep = ";" if ";" in line and "," not in line else ","
        parts = next(csv.reader([line], delimiter=sep))
        if len(parts) >= 2:
            key_norm = parts[0].strip().lower()
            if key_norm in APPLE_META_KEYS:
                apple_hits += 1
                metadata[APPLE_META_KEYS[key_norm]] = ",".join(parts[1:]).strip()
                data_start_line = idx + 1
                continue
        if apple_hits > 0:
            # First numeric sample after metadata (even without blank separator)
            if _try_float(line, allow_eu_comma=True) is not None or (
                len(parts) == 1 and _try_float(parts[0], allow_eu_comma=True) is not None
            ):
                data_start_line = idx
                break
        if idx > 15 and apple_hits == 0:
            break

    if apple_hits >= 2:
        fs = _parse_sample_rate(metadata.get("sample_rate", ""), fallback=512.0)
        vals: list[float] = []
        for line in raw_lines[data_start_line:]:
            if not line:
                continue
            row = next(csv.reader([line], delimiter=","))
            if len(row) == 1:
                v = _try_float(row[0], allow_eu_comma=True)
            elif len(row) == 2 and re.fullmatch(r"[+-]?\d+,\d+", line):
                v = _try_float(line, allow_eu_comma=True)
            else:
                v = _try_float(row[-1], allow_eu_comma=True)
            if v is not None:
                vals.append(v)

        arr = np.asarray(vals, dtype=np.float32)
        if arr.size < 200:
            raise ValueError(f"Apple Health CSV yielded only {arr.size} samples (need >= 200).")
        lead_name = metadata.get("lead", "Lead I") or "Lead I"
        return ParsedECG(
            samples=arr,
            leads_12=None,
            sampling_rate_hz=fs,
            duration_sec=float(arr.size) / fs,
            format_name="apple_health",
            metadata=metadata,
            channel_names=[lead_name],
            selected_channel=0,
        )

    # 2) Generic CSV / TSV / whitespace-delimited waveforms
    delim = _detect_delimiter(non_empty)
    rows: list[list[str]] = []
    if delim in (",", ";", "\t"):
        reader = csv.reader(io.StringIO("\n".join(non_empty)), delimiter=delim)
        rows = [[c.strip() for c in r if c.strip() != ""] for r in reader if any(c.strip() for c in r)]
    else:
        rows = [ln.split() for ln in non_empty]

    # Single-column whitespace fallback if lines had multiple space-separated tokens on one line
    if all(len(r) == 1 for r in rows) and any(" " in r[0] for r in rows):
        expanded: list[list[str]] = []
        for r in rows:
            expanded.append(r[0].split())
        rows = expanded

    # Check if row 0 is header
    headers: list[str] | None = None
    first_row_nums = [_try_float(c, allow_eu_comma=(delim == ";")) for c in rows[0]]
    if any(v is None for v in first_row_nums) and len(rows) > 1:
        headers = rows[0]
        body_rows = rows[1:]
    else:
        body_rows = rows

    # Flat whitespace / comma list on few lines (e.g. a single row of 1000 numbers)
    if len(body_rows) <= 3 and max((len(r) for r in body_rows), default=0) >= 200 and headers is None:
        flat: list[float] = []
        for r in body_rows:
            for c in r:
                v = _try_float(c, allow_eu_comma=(delim == ";"))
                if v is not None:
                    flat.append(v)
        arr = np.asarray(flat, dtype=np.float32)
        if arr.size < 200:
            raise ValueError("ECG data must contain at least 200 finite samples.")
        return ParsedECG(
            samples=arr,
            leads_12=None,
            sampling_rate_hz=float(default_fs),
            duration_sec=float(arr.size) / float(default_fs),
            format_name="csv_single",
            metadata={},
            channel_names=["Lead I"],
            selected_channel=0,
        )

    parsed_rows: list[list[float]] = []
    target_cols = max((len(r) for r in body_rows[:20]), default=1)
    for r in body_rows:
        if len(r) < target_cols:
            continue
        vals_row: list[float] = []
        ok = True
        for c in r[:target_cols]:
            v = _try_float(c, allow_eu_comma=(delim == ";"))
            if v is None:
                ok = False
                break
            vals_row.append(v)
        if ok:
            parsed_rows.append(vals_row)

    if len(parsed_rows) < 200:
        raise ValueError(f"Parsed only {len(parsed_rows)} valid numeric rows (need >= 200).")

    mat = np.asarray(parsed_rows, dtype=np.float32)  # (N, C)
    n_samples, n_cols = mat.shape
    col_names = headers[:n_cols] if headers and len(headers) >= n_cols else [f"Ch {i + 1}" for i in range(n_cols)]

    # Check if all 12 standard leads exist
    upper_map = {name.strip().upper(): idx for idx, name in enumerate(col_names)}
    if all(lead in upper_map for lead in LEAD_NAMES):
        lead_indices = [upper_map[lead] for lead in LEAD_NAMES]
        leads_12 = mat[:, lead_indices].T.copy()  # (12, N)
        sel_idx = 0
        if isinstance(channel, str) and channel.strip().upper() in LEAD_NAMES:
            sel_idx = LEAD_NAMES.index(channel.strip().upper())
        elif isinstance(channel, int) and 0 <= channel < 12:
            sel_idx = channel
        return ParsedECG(
            samples=leads_12[sel_idx].copy(),
            leads_12=leads_12,
            sampling_rate_hz=float(default_fs),
            duration_sec=float(n_samples) / float(default_fs),
            format_name="csv_12lead",
            metadata={},
            channel_names=list(LEAD_NAMES),
            selected_channel=sel_idx,
        )

    # Check if column 0 is a monotonic time or sample-index axis
    fs = float(default_fs)
    sig_start_col = 0
    fmt = "csv_single" if n_cols == 1 else "csv_multi"
    if n_cols >= 2:
        col0 = mat[:, 0].astype(np.float64)
        diffs = np.diff(col0)
        if np.all(diffs > 0):
            h0 = col_names[0].strip().lower()
            looks_like_time_name = any(tok in h0 for tok in ("time", "sec", "ms", "ts", "sample", "idx", "index", "时间"))
            if looks_like_time_name or n_cols == 2:
                sig_start_col = 1
                fmt = "csv_timeseries"
                dt = float(np.median(diffs))
                is_int_index = np.all(np.abs(diffs - 1.0) < 1e-4) and abs(col0[0] - round(col0[0])) < 1e-4
                if "ms" in h0 and dt > 0:
                    fs = round(1000.0 / dt, 2)
                elif not is_int_index and 0.0001 <= dt <= 0.05:
                    fs = round(1.0 / dt, 2)

    sig_cols = list(range(sig_start_col, n_cols))
    sig_names = [col_names[i] for i in sig_cols]

    sel_rel = 0
    if isinstance(channel, str):
        for i, nm in enumerate(sig_names):
            if nm.strip().lower() == channel.strip().lower():
                sel_rel = i
                break
    elif isinstance(channel, int) and 0 <= channel < len(sig_cols):
        sel_rel = channel

    chosen_col = sig_cols[sel_rel]
    samples = mat[:, chosen_col].copy()
    return ParsedECG(
        samples=samples,
        leads_12=None,
        sampling_rate_hz=fs,
        duration_sec=float(n_samples) / fs,
        format_name=fmt,
        metadata={},
        channel_names=sig_names,
        selected_channel=sel_rel,
    )


def extract_window_10s(
    signal_1d: np.ndarray,
    fs: float,
    start_sec: float = 0.0,
    target_fs: int = 100,
    target_len: int = 1000,
) -> np.ndarray:
    """Slice a 10-second window starting at ``start_sec`` and anti-aliased resample to 1000 samples."""
    arr = np.asarray(signal_1d, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 200:
        raise ValueError(f"Signal too short ({arr.size} samples); need at least 200.")

    eff_fs = float(fs) if fs > 0 else float(target_fs)
    win_len = max(1, int(round(10.0 * eff_fs)))
    if arr.size > win_len:
        max_start = arr.size - win_len
        start_idx = max(0, min(int(round(start_sec * eff_fs)), max_start))
        segment = arr[start_idx : start_idx + win_len]
    else:
        segment = arr

    if eff_fs > target_fs * 1.1:
        k = max(1, int(round(eff_fs / float(target_fs))))
        if k > 1 and segment.size > k * 2:
            left = k // 2
            right = k - 1 - left
            padded = np.pad(segment, (left, right), mode="edge")
            kernel = np.ones(k, dtype=np.float64) / float(k)
            segment = np.convolve(padded, kernel, mode="valid")

    if segment.size == target_len:
        return segment.astype(np.float32)

    x_old = np.linspace(0.0, 1.0, num=segment.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
    return np.interp(x_new, x_old, segment).astype(np.float32)


def load_ecg_file(
    path: str | Path,
    channel: int | str | None = None,
    default_fs: float = 100.0,
) -> ParsedECG:
    """Load an ECG recording from CSV, TXT, TSV, JSON, or WFDB (.hea)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"ECG file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".hea":
        import wfdb

        record = wfdb.rdrecord(str(p.with_suffix("")))
        sig = np.asarray(record.p_signal, dtype=np.float32)  # (N, C)
        fs = float(getattr(record, "fs", default_fs))
        sig_names = list(getattr(record, "sig_name", [f"Ch {i + 1}" for i in range(sig.shape[1])]))
        upper_map = {nm.strip().upper(): i for i, nm in enumerate(sig_names)}
        leads_12: np.ndarray | None = None
        if all(ld in upper_map for ld in LEAD_NAMES):
            leads_12 = sig[:, [upper_map[ld] for ld in LEAD_NAMES]].T.copy()
        sel_idx = 0
        if isinstance(channel, str):
            for i, nm in enumerate(sig_names):
                if nm.strip().lower() == channel.strip().lower():
                    sel_idx = i
                    break
        elif isinstance(channel, int) and 0 <= channel < sig.shape[1]:
            sel_idx = channel
        return ParsedECG(
            samples=sig[:, sel_idx].copy(),
            leads_12=leads_12,
            sampling_rate_hz=fs,
            duration_sec=float(sig.shape[0]) / fs,
            format_name="wfdb",
            metadata={"record": p.stem},
            channel_names=sig_names,
            selected_channel=sel_idx,
        )

    text = p.read_text(encoding="utf-8", errors="replace")
    if suffix == ".json":
        obj: Any = json.loads(text)
        fs = float(default_fs)
        if isinstance(obj, dict):
            fs = float(obj.get("sampling_rate_hz", obj.get("fs", default_fs)))
            raw = obj.get("signal_1lead") or obj.get("samples") or obj.get("lead1")
            if raw is None and "signals_12lead" in obj:
                mat = np.asarray(obj["signals_12lead"], dtype=np.float32)
                return ParsedECG(
                    samples=mat[0].copy(),
                    leads_12=mat if mat.shape[0] == 12 else None,
                    sampling_rate_hz=fs,
                    duration_sec=float(mat.shape[1]) / fs,
                    format_name="json",
                    metadata={},
                    channel_names=list(LEAD_NAMES) if mat.shape[0] == 12 else ["Ch 1"],
                    selected_channel=0,
                )
            arr = np.asarray(raw, dtype=np.float32).ravel()
        elif isinstance(obj, list):
            arr = np.asarray(obj, dtype=np.float32).ravel()
        else:
            raise ValueError("Unsupported JSON structure for ECG waveform.")
        if arr.size < 200:
            raise ValueError("JSON ECG array must have at least 200 samples.")
        return ParsedECG(
            samples=arr,
            leads_12=None,
            sampling_rate_hz=fs,
            duration_sec=float(arr.size) / fs,
            format_name="json",
            metadata={},
            channel_names=["Lead I"],
            selected_channel=0,
        )

    return parse_ecg_csv_text(text, channel=channel, default_fs=default_fs)
