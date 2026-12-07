"""Run the complete CardioDistill experimental suite on PTB-XL 100 Hz.

Includes:
1. 3-seed main comparison (Teacher-12L, Student-1L-Base, RespKD, FeatKD, CardioDistill-1L)
2. Seed-42 component & lead ablations (NoGate, T=1.0, T=4.0, Lead II, 2-Lead I+II)
3. 3-seed wearable physiological noise robustness benchmark (Clean, 20/15/10/5 dB)
4. Parameter counts, CPU latency benchmark, summary.json and main_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cardiodistill import SUPERCLASSES
from cardiodistill.data.ptbxl import (
    PTBXLDataset,
    load_processed_npz,
    normalize_ecg,
    verify_patient_splits,
)
from cardiodistill.models.multiscale_resnet1d import FeatureProjector, MultiScaleSEResNet1D
from cardiodistill.robustness.noise import inject_wearable_noise
from cardiodistill.training.distillation import (
    ConfidenceGatedDualKDLoss,
    evaluate_model,
    set_seed,
    train_model,
)
from cardiodistill.training.metrics import (
    benchmark_cpu_latency_ms,
    compute_multilabel_metrics,
    count_parameters,
)

SEEDS = [42, 1024, 2025]
EPOCHS = 28
PATIENCE = 7
BATCH_SIZE = 128
LR = 1.2e-3
WEIGHT_DECAY = 1e-4


def _save_run_outputs(
    run_name: str,
    res: dict[str, Any],
    extra: dict[str, Any],
    runs_dir: Path,
    preds_dir: Path,
) -> dict[str, Any]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_name": run_name,
        **extra,
        "best_epoch": int(res["best_epoch"]),
        "best_val_macro_auroc": float(res["best_val_macro_auroc"]),
        "total_train_sec": round(float(res["total_train_sec"]), 2),
        "peak_vram_mb": round(float(res["peak_vram_mb"]), 1),
        "optimal_thresholds": res["optimal_thresholds"],
        "val_metrics": res["val_metrics"],
        "test_metrics": res["test_metrics"],
        "history": res["history"],
        "checkpoint_path": res["checkpoint_path"],
    }
    (runs_dir / f"{run_name}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.savez_compressed(
        preds_dir / f"{run_name}_test.npz",
        y_true=res["test_y_true"].astype(np.float32),
        y_prob=res["test_y_prob"].astype(np.float32),
    )
    return payload


def _load_existing_run(run_name: str, runs_dir: Path, preds_dir: Path, ckpt_path: Path) -> dict[str, Any] | None:
    run_json = runs_dir / f"{run_name}.json"
    pred_npz = preds_dir / f"{run_name}_test.npz"
    if run_json.exists() and pred_npz.exists() and ckpt_path.exists():
        print(f"[resume] Skipping completed run: {run_name}", flush=True)
        return json.loads(run_json.read_text(encoding="utf-8"))
    return None


def _run_single(
    *,
    run_name: str,
    seed: int,
    in_channels: int,
    base_channels: int,
    lead_indices: tuple[int, ...],
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    device: torch.device,
    ckpt_dir: Path,
    runs_dir: Path,
    preds_dir: Path,
    teacher_ckpt: Path | None = None,
    temperature: float = 2.0,
    lambda_resp: float = 0.0,
    lambda_feat: float = 0.0,
    use_confidence_gate: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    cached = _load_existing_run(run_name, runs_dir, preds_dir, ckpt_path)
    if cached is not None:
        return cached

    set_seed(seed)
    use_kd = teacher_ckpt is not None and (lambda_resp > 0.0 or lambda_feat > 0.0)

    train_ds = PTBXLDataset(
        X_train,
        Y_train,
        lead_indices=lead_indices,
        return_12lead=use_kd,
        augment=True,
        seed=seed,
        pre_normalized=True,
    )
    val_ds = PTBXLDataset(X_val, Y_val, lead_indices=lead_indices, augment=False, pre_normalized=True)
    test_ds = PTBXLDataset(X_test, Y_test, lead_indices=lead_indices, augment=False, pre_normalized=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)

    model = MultiScaleSEResNet1D(in_channels=in_channels, num_classes=len(SUPERCLASSES), base_channels=base_channels)
    n_params = count_parameters(model, trainable_only=False)

    teacher_model = None
    projector = None
    kd_loss_fn = None
    if use_kd and teacher_ckpt is not None:
        t_state = torch.load(teacher_ckpt, map_location=device, weights_only=True)
        teacher_model = MultiScaleSEResNet1D(
            in_channels=int(t_state["in_channels"]),
            num_classes=int(t_state["num_classes"]),
            base_channels=int(t_state["base_channels"]),
        )
        teacher_model.load_state_dict(t_state["model_state_dict"])
        if lambda_feat > 0.0:
            projector = FeatureProjector(model.feature_dim, teacher_model.feature_dim)
        kd_loss_fn = ConfidenceGatedDualKDLoss(
            temperature=temperature,
            lambda_resp=lambda_resp,
            lambda_feat=lambda_feat,
            use_confidence_gate=use_confidence_gate,
        )

    print(
        f"[train] {run_name} | params={n_params:,} | leads={lead_indices} | "
        f"KD={use_kd} (T={temperature}, resp={lambda_resp}, feat={lambda_feat}, gate={use_confidence_gate})",
        flush=True,
    )
    res = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        checkpoint_path=ckpt_path,
        epochs=EPOCHS,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
        teacher_model=teacher_model,
        projector=projector,
        kd_loss_fn=kd_loss_fn,
    )
    tm = res["test_metrics"]
    print(
        f"[done]  {run_name} | best_ep={res['best_epoch']} | "
        f"test_AUROC={tm['macro_auroc']:.4f} | MI={tm['per_class_auroc']['MI']:.4f} | "
        f"STTC={tm['per_class_auroc']['STTC']:.4f} | {res['total_train_sec']:.1f}s",
        flush=True,
    )
    meta = {
        "seed": seed,
        "params": n_params,
        "in_channels": in_channels,
        "base_channels": base_channels,
        "lead_indices": list(lead_indices),
        "temperature": temperature if use_kd else None,
        "lambda_resp": lambda_resp if use_kd else 0.0,
        "lambda_feat": lambda_feat if use_kd else 0.0,
        "use_confidence_gate": use_confidence_gate if use_kd else False,
        **(extra or {}),
    }
    return _save_run_outputs(run_name, res, meta, runs_dir, preds_dir)


def _aggregate_group(runs: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["macro_auroc", "macro_auprc", "macro_f1", "ece"]
    agg: dict[str, Any] = {
        "n_seeds": len(runs),
        "params": runs[0]["params"],
    }
    for k in keys:
        vals = [float(r["test_metrics"][k]) for r in runs]
        agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)}
    per_class: dict[str, Any] = {}
    for cls in SUPERCLASSES:
        vals = [float(r["test_metrics"]["per_class_auroc"][cls]) for r in runs]
        per_class[cls] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)}
    agg["per_class_auroc"] = per_class
    return agg


def _run_noise_benchmark(
    X_test_raw: np.ndarray,
    Y_test: np.ndarray,
    ckpt_dir: Path,
    device: torch.device,
    out_path: Path,
) -> dict[str, Any]:
    if out_path.exists():
        print(f"[resume] Using existing noise benchmark: {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    raw_lead1 = X_test_raw[:, 0:1, :].astype(np.float32)
    noise_types = ["baseline_wander", "emg", "powerline_50hz", "combined"]
    snr_levels: list[float | None] = [None, 20.0, 15.0, 10.0, 5.0]
    models_spec = [
        ("student_1l_base", "student_1l_base"),
        ("cardiodistill_1l", "cardiodistill_1l"),
    ]

    raw_results: dict[str, Any] = {}
    for model_key, prefix in models_spec:
        raw_results[model_key] = {}
        for nt in noise_types:
            raw_results[model_key][nt] = {}
            for snr in snr_levels:
                snr_key = "clean" if snr is None else f"{int(snr)}dB"
                seed_aurocs: list[float] = []
                seed_mi: list[float] = []
                seed_sttc: list[float] = []

                for seed in SEEDS:
                    ckpt = torch.load(ckpt_dir / f"{prefix}_s{seed}.pt", map_location=device, weights_only=True)
                    model = MultiScaleSEResNet1D(
                        in_channels=int(ckpt["in_channels"]),
                        num_classes=int(ckpt["num_classes"]),
                        base_channels=int(ckpt["base_channels"]),
                    ).to(device)
                    model.load_state_dict(ckpt["model_state_dict"])

                    if snr is None:
                        noisy = raw_lead1
                    else:
                        noisy = inject_wearable_noise(raw_lead1, noise_type=nt, snr_db=snr, fs=100, seed=5000 + seed)
                    normed = normalize_ecg(noisy)

                    ds = torch.utils.data.TensorDataset(torch.from_numpy(normed), torch.from_numpy(Y_test))
                    loader = DataLoader(ds, batch_size=256, shuffle=False)
                    metrics, _, _ = evaluate_model(model, loader, device)
                    seed_aurocs.append(float(metrics["macro_auroc"]))
                    seed_mi.append(float(metrics["per_class_auroc"]["MI"]))
                    seed_sttc.append(float(metrics["per_class_auroc"]["STTC"]))

                raw_results[model_key][nt][snr_key] = {
                    "macro_auroc_mean": round(float(np.mean(seed_aurocs)), 4),
                    "macro_auroc_std": round(float(np.std(seed_aurocs, ddof=1)), 4),
                    "mi_auroc_mean": round(float(np.mean(seed_mi)), 4),
                    "sttc_auroc_mean": round(float(np.mean(seed_sttc)), 4),
                    "per_seed": [round(x, 4) for x in seed_aurocs],
                }
                print(
                    f"[noise] {model_key} | {nt} @ {snr_key}: Macro-AUROC={np.mean(seed_aurocs):.4f}",
                    flush=True,
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(raw_results, indent=2, ensure_ascii=False), encoding="utf-8")
    return raw_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CardioDistill experiments.")
    parser.add_argument("--npz", type=Path, default=Path("data/processed/ptbxl_100hz_superclass.npz"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[exp] Using device: {device}", flush=True)

    data = load_processed_npz(args.npz)
    X_raw, Y, folds, pids = data["X"], data["Y"], data["folds"], data["patient_ids"]
    split_info = verify_patient_splits(pids, folds)
    print(f"[exp] Patient-disjoint split verified: {split_info}", flush=True)

    print("[exp] Pre-normalizing 21,388 x 12 x 1000 signals once in memory...", flush=True)
    X_norm = normalize_ecg(X_raw)

    train_mask = (folds >= 1) & (folds <= 8)
    val_mask = folds == 9
    test_mask = folds == 10

    X_train, Y_train = X_norm[train_mask], Y[train_mask]
    X_val, Y_val = X_norm[val_mask], Y[val_mask]
    X_test, Y_test = X_norm[test_mask], Y[test_mask]
    X_test_raw = X_raw[test_mask]

    runs_ckpt_dir = args.ckpt_dir / "runs"
    runs_ckpt_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = args.out_dir / "runs"
    preds_dir = args.out_dir / "preds"

    groups: dict[str, list[dict[str, Any]]] = {
        "Teacher-12L": [],
        "Student-1L-Base": [],
        "Student-1L-RespKD": [],
        "Student-1L-FeatKD": [],
        "CardioDistill-1L": [],
    }

    for seed in SEEDS:
        t_run = _run_single(
            run_name=f"teacher_12l_s{seed}",
            seed=seed,
            in_channels=12,
            base_channels=64,
            lead_indices=tuple(range(12)),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
            extra={"group": "Teacher-12L"},
        )
        groups["Teacher-12L"].append(t_run)
        t_ckpt = runs_ckpt_dir / f"teacher_12l_s{seed}.pt"

        groups["Student-1L-Base"].append(
            _run_single(
                run_name=f"student_1l_base_s{seed}",
                seed=seed,
                in_channels=1,
                base_channels=32,
                lead_indices=(0,),
                X_train=X_train,
                Y_train=Y_train,
                X_val=X_val,
                Y_val=Y_val,
                X_test=X_test,
                Y_test=Y_test,
                device=device,
                ckpt_dir=runs_ckpt_dir,
                runs_dir=runs_dir,
                preds_dir=preds_dir,
                extra={"group": "Student-1L-Base"},
            )
        )

        groups["Student-1L-RespKD"].append(
            _run_single(
                run_name=f"student_1l_respkd_s{seed}",
                seed=seed,
                in_channels=1,
                base_channels=32,
                lead_indices=(0,),
                X_train=X_train,
                Y_train=Y_train,
                X_val=X_val,
                Y_val=Y_val,
                X_test=X_test,
                Y_test=Y_test,
                device=device,
                ckpt_dir=runs_ckpt_dir,
                runs_dir=runs_dir,
                preds_dir=preds_dir,
                teacher_ckpt=t_ckpt,
                temperature=2.0,
                lambda_resp=1.0,
                lambda_feat=0.0,
                use_confidence_gate=True,
                extra={"group": "Student-1L-RespKD"},
            )
        )

        groups["Student-1L-FeatKD"].append(
            _run_single(
                run_name=f"student_1l_featkd_s{seed}",
                seed=seed,
                in_channels=1,
                base_channels=32,
                lead_indices=(0,),
                X_train=X_train,
                Y_train=Y_train,
                X_val=X_val,
                Y_val=Y_val,
                X_test=X_test,
                Y_test=Y_test,
                device=device,
                ckpt_dir=runs_ckpt_dir,
                runs_dir=runs_dir,
                preds_dir=preds_dir,
                teacher_ckpt=t_ckpt,
                temperature=2.0,
                lambda_resp=0.0,
                lambda_feat=0.5,
                use_confidence_gate=True,
                extra={"group": "Student-1L-FeatKD"},
            )
        )

        groups["CardioDistill-1L"].append(
            _run_single(
                run_name=f"cardiodistill_1l_s{seed}",
                seed=seed,
                in_channels=1,
                base_channels=32,
                lead_indices=(0,),
                X_train=X_train,
                Y_train=Y_train,
                X_val=X_val,
                Y_val=Y_val,
                X_test=X_test,
                Y_test=Y_test,
                device=device,
                ckpt_dir=runs_ckpt_dir,
                runs_dir=runs_dir,
                preds_dir=preds_dir,
                teacher_ckpt=t_ckpt,
                temperature=2.0,
                lambda_resp=1.0,
                lambda_feat=0.5,
                use_confidence_gate=True,
                extra={"group": "CardioDistill-1L"},
            )
        )

    # Copy seed-42 canonical checkpoints for repository & demo workbench
    shutil.copy2(runs_ckpt_dir / "teacher_12l_s42.pt", args.ckpt_dir / "teacher_12l.pt")
    shutil.copy2(runs_ckpt_dir / "student_1l_base_s42.pt", args.ckpt_dir / "student_1l_baseline.pt")
    shutil.copy2(runs_ckpt_dir / "cardiodistill_1l_s42.pt", args.ckpt_dir / "student_1l_cardiodistill.pt")

    # Seed-42 Ablation & Lead Configuration Runs
    t_ckpt_42 = runs_ckpt_dir / "teacher_12l_s42.pt"
    ablations = {
        "NoGate": _run_single(
            run_name="cardiodistill_nogate_s42",
            seed=42,
            in_channels=1,
            base_channels=32,
            lead_indices=(0,),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
            teacher_ckpt=t_ckpt_42,
            temperature=2.0,
            lambda_resp=1.0,
            lambda_feat=0.5,
            use_confidence_gate=False,
        ),
        "Temp-1.0": _run_single(
            run_name="cardiodistill_t1_s42",
            seed=42,
            in_channels=1,
            base_channels=32,
            lead_indices=(0,),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
            teacher_ckpt=t_ckpt_42,
            temperature=1.0,
            lambda_resp=1.0,
            lambda_feat=0.5,
            use_confidence_gate=True,
        ),
        "Temp-4.0": _run_single(
            run_name="cardiodistill_t4_s42",
            seed=42,
            in_channels=1,
            base_channels=32,
            lead_indices=(0,),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
            teacher_ckpt=t_ckpt_42,
            temperature=4.0,
            lambda_resp=1.0,
            lambda_feat=0.5,
            use_confidence_gate=True,
        ),
        "Lead-II-Base": _run_single(
            run_name="student_lead2_base_s42",
            seed=42,
            in_channels=1,
            base_channels=32,
            lead_indices=(1,),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
        ),
        "Lead-II-CardioDistill": _run_single(
            run_name="cardiodistill_lead2_s42",
            seed=42,
            in_channels=1,
            base_channels=32,
            lead_indices=(1,),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
            teacher_ckpt=t_ckpt_42,
            temperature=2.0,
            lambda_resp=1.0,
            lambda_feat=0.5,
            use_confidence_gate=True,
        ),
        "2-Lead-Base": _run_single(
            run_name="student_2lead_base_s42",
            seed=42,
            in_channels=2,
            base_channels=32,
            lead_indices=(0, 1),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
        ),
        "2-Lead-CardioDistill": _run_single(
            run_name="cardiodistill_2lead_s42",
            seed=42,
            in_channels=2,
            base_channels=32,
            lead_indices=(0, 1),
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            device=device,
            ckpt_dir=runs_ckpt_dir,
            runs_dir=runs_dir,
            preds_dir=preds_dir,
            teacher_ckpt=t_ckpt_42,
            temperature=2.0,
            lambda_resp=1.0,
            lambda_feat=0.5,
            use_confidence_gate=True,
        ),
    }

    # Noise robustness benchmark
    noise_results = _run_noise_benchmark(
        X_test_raw, Y_test, runs_ckpt_dir, device, args.out_dir / "noise_robustness.json"
    )

    # CPU latency benchmark
    t_cpu = MultiScaleSEResNet1D(in_channels=12, num_classes=5, base_channels=64)
    s_cpu = MultiScaleSEResNet1D(in_channels=1, num_classes=5, base_channels=32)
    teacher_cpu_ms = benchmark_cpu_latency_ms(t_cpu, input_shape=(1, 12, 1000))
    student_cpu_ms = benchmark_cpu_latency_ms(s_cpu, input_shape=(1, 1, 1000))

    main_summary = {name: _aggregate_group(runs) for name, runs in groups.items()}
    ablation_summary = {
        k: {
            "macro_auroc": round(float(v["test_metrics"]["macro_auroc"]), 4),
            "macro_auprc": round(float(v["test_metrics"]["macro_auprc"]), 4),
            "macro_f1": round(float(v["test_metrics"]["macro_f1"]), 4),
            "ece": round(float(v["test_metrics"]["ece"]), 4),
            "per_class_auroc": {
                c: round(float(v["test_metrics"]["per_class_auroc"][c]), 4) for c in SUPERCLASSES
            },
        }
        for k, v in ablations.items()
    }

    summary = {
        "dataset_splits": split_info,
        "seeds": SEEDS,
        "hyperparameters": {
            "epochs_max": EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
        },
        "efficiency": {
            "teacher_12l_params": count_parameters(t_cpu, trainable_only=False),
            "student_1l_params": count_parameters(s_cpu, trainable_only=False),
            "param_reduction_pct": round(
                (1.0 - count_parameters(s_cpu) / count_parameters(t_cpu)) * 100.0, 2
            ),
            "teacher_12l_cpu_ms": round(teacher_cpu_ms, 2),
            "student_1l_cpu_ms": round(student_cpu_ms, 2),
        },
        "main_comparison": main_summary,
        "ablations_seed42": ablation_summary,
        "noise_robustness": noise_results,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_path = args.out_dir / "main_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Model",
                "Params",
                "Macro-AUROC",
                "Macro-AUPRC",
                "Macro-F1",
                "ECE",
                "NORM",
                "MI",
                "STTC",
                "CD",
                "HYP",
            ]
        )
        for model_name, stats in main_summary.items():
            writer.writerow(
                [
                    model_name,
                    stats["params"],
                    f"{stats['macro_auroc']['mean']:.4f} ± {stats['macro_auroc']['std']:.4f}",
                    f"{stats['macro_auprc']['mean']:.4f} ± {stats['macro_auprc']['std']:.4f}",
                    f"{stats['macro_f1']['mean']:.4f} ± {stats['macro_f1']['std']:.4f}",
                    f"{stats['ece']['mean']:.4f} ± {stats['ece']['std']:.4f}",
                    *[
                        f"{stats['per_class_auroc'][c]['mean']:.4f} ± {stats['per_class_auroc'][c]['std']:.4f}"
                        for c in SUPERCLASSES
                    ],
                ]
            )

    print("[exp] All experiments finished and saved to experiments/results/summary.json", flush=True)


if __name__ == "__main__":
    main()
