"""PTB-XL dataset parsing, superclass multi-label mapping, and PyTorch Dataset."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from cardiodistill import SUPERCLASSES

SUPERCLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(SUPERCLASSES)}


def load_ptbxl_metadata(data_dir: str | Path) -> pd.DataFrame:
    """Load PTB-XL metadata and map diagnostic SCP codes to 5 superclass labels.

    Follows the canonical PTB-XL superdiagnostic benchmark aggregation:
    only statements marked with ``diagnostic == 1`` in ``scp_statements.csv``
    are mapped to their ``diagnostic_class`` among ``NORM, MI, STTC, CD, HYP``.
    Records with zero valid superclass labels are dropped.
    """
    root = Path(data_dir)
    db_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"
    if not db_path.exists():
        raise FileNotFoundError(f"Missing ptbxl_database.csv at {db_path}")
    if not scp_path.exists():
        raise FileNotFoundError(f"Missing scp_statements.csv at {scp_path}")

    df = pd.read_csv(db_path)
    scp_df = pd.read_csv(scp_path, index_col=0)
    diag_scp = scp_df[scp_df["diagnostic"] == 1]
    code_to_super: dict[str, str] = {
        str(code): str(row["diagnostic_class"])
        for code, row in diag_scp.iterrows()
        if pd.notna(row["diagnostic_class"]) and str(row["diagnostic_class"]) in SUPERCLASS_TO_IDX
    }

    parsed_codes = df["scp_codes"].apply(ast.literal_eval)
    labels = np.zeros((len(df), len(SUPERCLASSES)), dtype=np.float32)
    valid_mask = np.zeros(len(df), dtype=bool)

    for idx, code_dict in enumerate(parsed_codes):
        row_classes = {
            code_to_super[k]
            for k in code_dict.keys()
            if k in code_to_super
        }
        if row_classes:
            valid_mask[idx] = True
            for cls_name in row_classes:
                labels[idx, SUPERCLASS_TO_IDX[cls_name]] = 1.0

    filtered = df.loc[valid_mask].copy().reset_index(drop=True)
    valid_labels = labels[valid_mask]
    for i, cls_name in enumerate(SUPERCLASSES):
        filtered[f"label_{cls_name}"] = valid_labels[:, i]
    filtered["superclasses"] = [
        [SUPERCLASSES[j] for j in range(len(SUPERCLASSES)) if row[j] > 0.5]
        for row in valid_labels
    ]
    return filtered


def normalize_ecg(signal: np.ndarray, clip_std: float = 10.0, eps: float = 1e-6) -> np.ndarray:
    """Apply per-lead z-score normalization along the time axis and clip outliers.

    Args:
        signal: Array of shape ``(C, L)`` or ``(N, C, L)``.
        clip_std: Symmetric clipping bound in standard deviations.
        eps: Numerical stability floor for standard deviation.
    """
    arr = np.asarray(signal, dtype=np.float32)
    mean = arr.mean(axis=-1, keepdims=True)
    std = arr.std(axis=-1, keepdims=True)
    normed = (arr - mean) / np.maximum(std, eps)
    return np.clip(normed, -clip_std, clip_std).astype(np.float32, copy=False)


def verify_patient_splits(
    patient_ids: np.ndarray,
    strat_folds: np.ndarray,
) -> dict[str, Any]:
    """Verify strict patient-disjoint splits across train (1-8), val (9), and test (10)."""
    pids = np.asarray(patient_ids)
    folds = np.asarray(strat_folds)

    train_mask = (folds >= 1) & (folds <= 8)
    val_mask = folds == 9
    test_mask = folds == 10

    train_pids = set(pids[train_mask].tolist())
    val_pids = set(pids[val_mask].tolist())
    test_pids = set(pids[test_mask].tolist())

    if train_pids & val_pids:
        raise AssertionError(f"Patient leakage between train and val: {len(train_pids & val_pids)}")
    if train_pids & test_pids:
        raise AssertionError(f"Patient leakage between train and test: {len(train_pids & test_pids)}")
    if val_pids & test_pids:
        raise AssertionError(f"Patient leakage between val and test: {len(val_pids & test_pids)}")

    return {
        "train_records": int(train_mask.sum()),
        "val_records": int(val_mask.sum()),
        "test_records": int(test_mask.sum()),
        "train_patients": len(train_pids),
        "val_patients": len(val_pids),
        "test_patients": len(test_pids),
        "patient_overlap_train_val": 0,
        "patient_overlap_train_test": 0,
        "patient_overlap_val_test": 0,
    }


def load_processed_npz(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load preprocessed PTB-XL 100 Hz archive into memory."""
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Processed archive not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


class PTBXLDataset(Dataset):
    """PyTorch Dataset supporting single-lead, multi-lead, and cross-lead KD pairs."""

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        lead_indices: tuple[int, ...] = (0,),
        return_12lead: bool = False,
        augment: bool = False,
        seed: int | None = None,
        pre_normalized: bool = False,
    ) -> None:
        if signals.ndim != 3 or signals.shape[1] != 12:
            raise ValueError(f"Expected signals of shape (N, 12, L), got {signals.shape}")
        if len(signals) != len(labels):
            raise ValueError("signals and labels must have matching length")
        self.signals = signals
        self.labels = np.asarray(labels, dtype=np.float32)
        self.lead_indices = tuple(lead_indices)
        self.return_12lead = return_12lead
        self.augment = augment
        self.pre_normalized = pre_normalized
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.signals)

    def _apply_augment(self, x: np.ndarray) -> np.ndarray:
        """Apply gentle physiological-preserving augmentations across all leads jointly."""
        scale = float(self._rng.uniform(0.9, 1.1))
        out = x * scale
        shift = int(self._rng.integers(-25, 26))
        if shift != 0:
            shifted = np.zeros_like(out)
            if shift > 0:
                shifted[:, shift:] = out[:, :-shift]
            else:
                shifted[:, :shift] = out[:, -shift:]
            out = shifted
        jitter = self._rng.normal(0.0, 0.02, size=out.shape).astype(np.float32)
        return out + jitter

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        if self.pre_normalized:
            full_12 = np.asarray(self.signals[idx], dtype=np.float32)
        else:
            full_12 = normalize_ecg(self.signals[idx])
        if self.augment:
            full_12 = self._apply_augment(full_12)
        student_x = np.ascontiguousarray(full_12[list(self.lead_indices), :])
        y = self.labels[idx]
        if self.return_12lead:
            return (
                torch.from_numpy(student_x),
                torch.from_numpy(np.ascontiguousarray(full_12)),
                torch.from_numpy(y),
            )
        return torch.from_numpy(student_x), torch.from_numpy(y)
