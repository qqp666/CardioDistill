"""1-epoch GPU smoke check for Teacher-12L and CardioDistill-1L on PTB-XL 100 Hz."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cardiodistill.data.ptbxl import PTBXLDataset, load_processed_npz, verify_patient_splits
from cardiodistill.models.multiscale_resnet1d import FeatureProjector, MultiScaleSEResNet1D
from cardiodistill.training.distillation import ConfidenceGatedDualKDLoss, set_seed, train_model
from cardiodistill.training.metrics import count_parameters


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[smoke] Device: {device} | Name: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    data = load_processed_npz("data/processed/ptbxl_100hz_superclass.npz")
    X, Y, folds, pids = data["X"], data["Y"], data["folds"], data["patient_ids"]
    split_info = verify_patient_splits(pids, folds)
    print(f"[smoke] Splits verified: {split_info}")

    train_mask = (folds >= 1) & (folds <= 8)
    val_mask = folds == 9
    test_mask = folds == 10

    t_train_ds = PTBXLDataset(X[train_mask], Y[train_mask], lead_indices=tuple(range(12)), augment=True, seed=42)
    t_val_ds = PTBXLDataset(X[val_mask], Y[val_mask], lead_indices=tuple(range(12)), augment=False)
    t_test_ds = PTBXLDataset(X[test_mask], Y[test_mask], lead_indices=tuple(range(12)), augment=False)

    t_train_loader = DataLoader(t_train_ds, batch_size=128, shuffle=True, num_workers=0, pin_memory=True)
    t_val_loader = DataLoader(t_val_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    t_test_loader = DataLoader(t_test_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    teacher = MultiScaleSEResNet1D(in_channels=12, num_classes=5, base_channels=64)
    print(f"[smoke] Teacher-12L params: {count_parameters(teacher):,}")
    t_res = train_model(
        model=teacher,
        train_loader=t_train_loader,
        val_loader=t_val_loader,
        test_loader=t_test_loader,
        device=device,
        checkpoint_path="checkpoints/smoke_teacher_12l.pt",
        epochs=1,
        lr=1e-3,
    )
    print(
        f"[smoke] Teacher 1-epoch: sec={t_res['total_train_sec']:.2f}s, "
        f"vram={t_res['peak_vram_mb']:.1f}MB, val_AUROC={t_res['val_metrics']['macro_auroc']:.4f}"
    )

    s_train_ds = PTBXLDataset(X[train_mask], Y[train_mask], lead_indices=(0,), return_12lead=True, augment=True, seed=42)
    s_val_ds = PTBXLDataset(X[val_mask], Y[val_mask], lead_indices=(0,), augment=False)
    s_test_ds = PTBXLDataset(X[test_mask], Y[test_mask], lead_indices=(0,), augment=False)

    s_train_loader = DataLoader(s_train_ds, batch_size=128, shuffle=True, num_workers=0, pin_memory=True)
    s_val_loader = DataLoader(s_val_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    s_test_loader = DataLoader(s_test_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    student = MultiScaleSEResNet1D(in_channels=1, num_classes=5, base_channels=32)
    projector = FeatureProjector(student.feature_dim, teacher.feature_dim)
    kd_loss = ConfidenceGatedDualKDLoss(temperature=2.0, lambda_resp=1.0, lambda_feat=0.5, use_confidence_gate=True)
    print(f"[smoke] Student-1L params: {count_parameters(student):,}")

    s_res = train_model(
        model=student,
        train_loader=s_train_loader,
        val_loader=s_val_loader,
        test_loader=s_test_loader,
        device=device,
        checkpoint_path="checkpoints/smoke_student_1l_kd.pt",
        epochs=1,
        lr=1e-3,
        teacher_model=teacher,
        projector=projector,
        kd_loss_fn=kd_loss,
    )
    print(
        f"[smoke] CardioDistill-1L 1-epoch: sec={s_res['total_train_sec']:.2f}s, "
        f"vram={s_res['peak_vram_mb']:.1f}MB, val_AUROC={s_res['val_metrics']['macro_auroc']:.4f}"
    )

    out = {
        "teacher_1ep": {
            "train_sec": round(t_res["total_train_sec"], 2),
            "peak_vram_mb": round(t_res["peak_vram_mb"], 1),
            "val_macro_auroc": round(t_res["val_metrics"]["macro_auroc"], 4),
            "params": count_parameters(teacher),
        },
        "student_kd_1ep": {
            "train_sec": round(s_res["total_train_sec"], 2),
            "peak_vram_mb": round(s_res["peak_vram_mb"], 1),
            "val_macro_auroc": round(s_res["val_metrics"]["macro_auroc"], 4),
            "params": count_parameters(student),
        },
    }
    Path("experiments/results").mkdir(parents=True, exist_ok=True)
    Path("experiments/results/smoke_gpu.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
