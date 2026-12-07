"""Download PTB-XL v1.0.3 (100 Hz only) and preprocess into a fast NPZ archive.

Prioritizes official PhysioNet AWS S3 (`physionet-open`), with automatic fallback
to `hf-mirror.com` and PhysioNet `remotezip`. Never downloads 500 Hz records and
never deletes any existing files.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import wfdb
from tqdm import tqdm

from cardiodistill import SUPERCLASSES
from cardiodistill.data.ptbxl import load_ptbxl_metadata, verify_patient_splits

S3_BASE = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3"
HF_MIRROR_BASE = "https://hf-mirror.com/datasets/roisincrtai/ptb-xl-1.0.3/resolve/main"
PHYSIONET_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=3)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _THREAD_LOCAL.session = sess
    return _THREAD_LOCAL.session


def _probe_base_url(timeout: float = 8.0) -> str | None:
    for name, base in [("PhysioNet-S3", S3_BASE), ("HF-Mirror", HF_MIRROR_BASE)]:
        url = f"{base}/scp_statements.csv"
        try:
            resp = _get_session().head(url, timeout=timeout, allow_redirects=True)
            if resp.status_code == 200:
                print(f"[download] Selected source: {name} ({base})")
                return base
        except requests.RequestException:
            continue
    return None


def _download_one(base_url: str, rel_path: str, raw_dir: Path, timeout: float = 20.0) -> tuple[str, bool, str]:
    target = raw_dir / rel_path
    if target.exists() and target.stat().st_size > 0:
        return rel_path, True, "cached"

    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"{base_url}/{rel_path}"
    sess = _get_session()
    for attempt in range(3):
        try:
            resp = sess.get(url, timeout=timeout)
            if resp.status_code == 200 and len(resp.content) > 0:
                target.write_bytes(resp.content)
                return rel_path, True, "downloaded"
        except requests.RequestException:
            if attempt == 2:
                break
    return rel_path, False, "failed"


def _download_via_remotezip(raw_dir: Path) -> None:
    from remotezip import RemoteZip

    print(f"[download] Falling back to PhysioNet RemoteZip: {PHYSIONET_ZIP_URL}")
    with RemoteZip(PHYSIONET_ZIP_URL) as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and (
                info.filename.endswith("ptbxl_database.csv")
                or info.filename.endswith("scp_statements.csv")
                or "/records100/" in info.filename
            )
        ]
        for info in tqdm(members, desc="RemoteZip records100"):
            parts = info.filename.split("/", 1)
            rel = parts[1] if len(parts) == 2 and parts[0].startswith("ptb-xl") else info.filename
            out_path = raw_dir / rel
            if out_path.exists() and out_path.stat().st_size > 0:
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(zf.read(info.filename))


def download_ptbxl_100hz(raw_dir: Path, workers: int = 32) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    base_url = _probe_base_url()

    if base_url is None:
        _download_via_remotezip(raw_dir)
        return

    for meta_file in ("ptbxl_database.csv", "scp_statements.csv"):
        _, ok, _ = _download_one(base_url, meta_file, raw_dir)
        if not ok:
            # Try fallback mirror if primary failed on metadata
            alt_base = HF_MIRROR_BASE if base_url == S3_BASE else S3_BASE
            _, ok_alt, _ = _download_one(alt_base, meta_file, raw_dir)
            if ok_alt:
                base_url = alt_base
            else:
                _download_via_remotezip(raw_dir)
                return

    db = pd.read_csv(raw_dir / "ptbxl_database.csv")
    rel_files: list[str] = []
    for rel_lr in db["filename_lr"].astype(str):
        rel_files.append(f"{rel_lr}.hea")
        rel_files.append(f"{rel_lr}.dat")

    missing = [f for f in rel_files if not (raw_dir / f).exists() or (raw_dir / f).stat().st_size == 0]
    print(f"[download] Total 100Hz WFDB files: {len(rel_files)} | Remaining to download: {len(missing)}")

    if not missing:
        return

    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_download_one, base_url, rel, raw_dir): rel for rel in missing}
        with tqdm(total=len(missing), desc="Downloading 100Hz ECG", unit="file") as pbar:
            for fut in as_completed(futures):
                rel, ok, _ = fut.result()
                if not ok:
                    failed.append(rel)
                pbar.update(1)

    if failed:
        alt_base = HF_MIRROR_BASE if base_url == S3_BASE else S3_BASE
        print(f"[download] Retrying {len(failed)} failed files from fallback source: {alt_base}")
        still_failed: list[str] = []
        with ThreadPoolExecutor(max_workers=min(16, workers)) as pool:
            futures = {pool.submit(_download_one, alt_base, rel, raw_dir): rel for rel in failed}
            for fut in as_completed(futures):
                rel, ok, _ = fut.result()
                if not ok:
                    still_failed.append(rel)
        if still_failed:
            raise RuntimeError(f"Failed to download {len(still_failed)} files, e.g. {still_failed[:5]}")


def preprocess_ptbxl_100hz(raw_dir: Path, out_npz: Path, stats_json: Path) -> dict[str, Any]:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    df = load_ptbxl_metadata(raw_dir)
    n_records = len(df)
    print(f"[preprocess] Valid superclass records: {n_records}")

    X = np.zeros((n_records, 12, 1000), dtype=np.float16)
    nan_records = 0

    for idx, rel_lr in enumerate(tqdm(df["filename_lr"].astype(str), desc="Reading WFDB 100Hz")):
        rec_path = str(raw_dir / rel_lr)
        sig, _ = wfdb.rdsamp(rec_path)
        if sig.shape != (1000, 12):
            raise ValueError(f"Unexpected signal shape {sig.shape} at {rec_path}")
        if not np.all(np.isfinite(sig)):
            nan_records += 1
            sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        X[idx] = sig.T.astype(np.float16)

    Y = df[[f"label_{c}" for c in SUPERCLASSES]].to_numpy(dtype=np.float32)
    folds = df["strat_fold"].to_numpy(dtype=np.int32)
    patient_ids = df["patient_id"].to_numpy(dtype=np.int64)
    ecg_ids = df["ecg_id"].to_numpy(dtype=np.int64)
    ages = df["age"].fillna(-1).to_numpy(dtype=np.float32)
    sexes = df["sex"].fillna(-1).to_numpy(dtype=np.int32)

    split_info = verify_patient_splits(patient_ids, folds)

    np.savez(
        out_npz,
        X=X,
        Y=Y,
        folds=folds,
        patient_ids=patient_ids,
        ecg_ids=ecg_ids,
        ages=ages,
        sexes=sexes,
    )

    class_counts = {c: int(Y[:, i].sum()) for i, c in enumerate(SUPERCLASSES)}
    split_class_counts = {}
    for split_name, mask in [
        ("train", (folds >= 1) & (folds <= 8)),
        ("val", folds == 9),
        ("test", folds == 10),
    ]:
        split_class_counts[split_name] = {
            c: int(Y[mask, i].sum()) for i, c in enumerate(SUPERCLASSES)
        }

    stats = {
        "total_raw_records": int(len(pd.read_csv(raw_dir / "ptbxl_database.csv"))),
        "valid_superclass_records": int(n_records),
        "unique_patients": int(len(np.unique(patient_ids))),
        "nan_records_sanitized": int(nan_records),
        "signal_shape_per_record": [12, 1000],
        "sampling_rate_hz": 100,
        "superclasses": list(SUPERCLASSES),
        "class_positive_counts": class_counts,
        "split_class_positive_counts": split_class_counts,
        "splits": split_info,
        "npz_path": str(out_npz),
        "npz_size_mb": round(out_npz.stat().st_size / (1024 ** 2), 2),
    }
    stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[preprocess] Saved {out_npz} ({stats['npz_size_mb']} MB)")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and preprocess PTB-XL 100 Hz dataset.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument("--out-npz", type=Path, default=Path("data/processed/ptbxl_100hz_superclass.npz"))
    parser.add_argument("--stats-json", type=Path, default=Path("data/processed/dataset_stats.json"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    download_ptbxl_100hz(args.raw_dir, workers=args.workers)
    if args.out_npz.exists() and args.stats_json.exists():
        print(f"[preprocess] Using existing {args.out_npz}")
        return
    preprocess_ptbxl_100hz(args.raw_dir, args.out_npz, args.stats_json)


if __name__ == "__main__":
    main()
