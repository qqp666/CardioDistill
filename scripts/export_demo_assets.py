"""Export 12 curated anonymized Fold-10 test cases for zero-download demo playback."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from cardiodistill import LEAD_NAMES, SUPERCLASSES
from cardiodistill.data.ptbxl import load_processed_npz, normalize_ecg
from cardiodistill.models.multiscale_resnet1d import MultiScaleSEResNet1D


def _resolve_ckpt(canonical: Path, fallback: Path) -> Path:
    if canonical.exists():
        return canonical
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Checkpoint not found at {canonical} or fallback {fallback}")


def _load_ckpt_model(path: Path, device: torch.device) -> MultiScaleSEResNet1D:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = MultiScaleSEResNet1D(
        in_channels=int(ckpt["in_channels"]),
        num_classes=int(ckpt["num_classes"]),
        base_channels=int(ckpt["base_channels"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Export 12 curated Fold-10 test cases.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    data = load_processed_npz("data/processed/ptbxl_100hz_superclass.npz")
    X, Y, folds, ecg_ids, ages, sexes = (
        data["X"],
        data["Y"],
        data["folds"],
        data["ecg_ids"],
        data["ages"],
        data["sexes"],
    )

    test_mask = folds == 10
    X_test = X[test_mask]
    Y_test = Y[test_mask]
    ecg_test = ecg_ids[test_mask]
    age_test = ages[test_mask]
    sex_test = sexes[test_mask]

    db = pd.read_csv("data/ptbxl/ptbxl_database.csv").set_index("ecg_id")

    teacher = _load_ckpt_model(
        _resolve_ckpt(Path("checkpoints/teacher_12l.pt"), Path("checkpoints/runs/teacher_12l_s42.pt")), device
    )
    base_1l = _load_ckpt_model(
        _resolve_ckpt(Path("checkpoints/student_1l_baseline.pt"), Path("checkpoints/runs/student_1l_base_s42.pt")), device
    )
    kd_1l = _load_ckpt_model(
        _resolve_ckpt(Path("checkpoints/student_1l_cardiodistill.pt"), Path("checkpoints/runs/cardiodistill_1l_s42.pt")),
        device,
    )

    X_norm = normalize_ecg(X_test)
    t_probs_list, b_probs_list, k_probs_list = [], [], []
    bs = 256
    for i in range(0, len(X_norm), bs):
        xb12 = torch.from_numpy(X_norm[i : i + bs]).to(device)
        xb1 = xb12[:, 0:1, :]
        t_probs_list.append(torch.sigmoid(teacher(xb12)).cpu().numpy())
        b_probs_list.append(torch.sigmoid(base_1l(xb1)).cpu().numpy())
        k_probs_list.append(torch.sigmoid(kd_1l(xb1)).cpu().numpy())

    t_probs = np.concatenate(t_probs_list, axis=0)
    b_probs = np.concatenate(b_probs_list, axis=0)
    k_probs = np.concatenate(k_probs_list, axis=0)

    selected: list[int] = []

    def _pick(indices: list[int], k: int) -> None:
        for idx in indices:
            if idx not in selected and len(selected) < 12:
                selected.append(int(idx))
                k -= 1
                if k <= 0:
                    break

    # 1. 2 NORM cases where all models agree well
    norm_cands = [
        i for i in range(len(Y_test))
        if Y_test[i].sum() == 1 and Y_test[i, 0] == 1 and k_probs[i, 0] > 0.85
    ]
    _pick(norm_cands, 2)

    # 2. 3 MI cases, prioritizing where CardioDistill rescues weak/missed 1L baseline
    mi_cands = [
        i for i in range(len(Y_test))
        if Y_test[i].sum() == 1 and Y_test[i, 1] == 1 and t_probs[i, 1] > 0.70
    ]
    mi_cands.sort(key=lambda i: float(k_probs[i, 1] - b_probs[i, 1]), reverse=True)
    _pick(mi_cands, 3)

    # 3. 2 STTC cases with strong distillation gain
    sttc_cands = [
        i for i in range(len(Y_test))
        if Y_test[i].sum() == 1 and Y_test[i, 2] == 1 and t_probs[i, 2] > 0.70
    ]
    sttc_cands.sort(key=lambda i: float(k_probs[i, 2] - b_probs[i, 2]), reverse=True)
    _pick(sttc_cands, 2)

    # 4. 2 CD cases
    cd_cands = [
        i for i in range(len(Y_test))
        if Y_test[i].sum() == 1 and Y_test[i, 3] == 1 and k_probs[i, 3] > 0.70
    ]
    cd_cands.sort(key=lambda i: float(k_probs[i, 3] - b_probs[i, 3]), reverse=True)
    _pick(cd_cands, 2)

    # 5. 1 HYP case
    hyp_cands = [
        i for i in range(len(Y_test))
        if Y_test[i].sum() == 1 and Y_test[i, 4] == 1 and k_probs[i, 4] > 0.65
    ]
    hyp_cands.sort(key=lambda i: float(k_probs[i, 4] - b_probs[i, 4]), reverse=True)
    _pick(hyp_cands, 1)

    # 6. 2 multi-label co-occurring cases (e.g. MI+STTC or MI+CD)
    multi_cands = [
        i for i in range(len(Y_test))
        if Y_test[i].sum() >= 2 and Y_test[i, 1] == 1
    ]
    multi_cands.sort(
        key=lambda i: float(np.mean(k_probs[i, Y_test[i] > 0.5]) - np.mean(b_probs[i, Y_test[i] > 0.5])),
        reverse=True,
    )
    _pick(multi_cands, 2)

    cases: list[dict[str, Any]] = []
    for rank, idx in enumerate(selected, start=1):
        eid = int(ecg_test[idx])
        row = db.loc[eid]
        scp = ast.literal_eval(str(row["scp_codes"]))
        gt = [SUPERCLASSES[j] for j in range(len(SUPERCLASSES)) if Y_test[idx, j] > 0.5]
        age_val = int(age_test[idx]) if age_test[idx] > 0 else None
        sex_val = int(sex_test[idx])
        sex_label = "男" if sex_val == 0 else ("女" if sex_val == 1 else "未知")

        sig_rounded = np.round(X_test[idx].astype(np.float32), 3).tolist()
        cases.append(
            {
                "case_id": f"CASE-{rank:02d}",
                "ecg_id": eid,
                "title": f"病例 {rank:02d} · {'+'.join(gt)}",
                "age": age_val,
                "sex": sex_label,
                "ground_truth": gt,
                "scp_codes": scp,
                "sampling_rate_hz": 100,
                "lead_names": list(LEAD_NAMES),
                "signals_12lead": sig_rounded,
            }
        )

    out_path = Path("demo_assets/cases.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"cases": cases}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"[demo] Exported {len(cases)} curated Fold-10 cases to {out_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
