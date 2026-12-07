"""Confidence-gated dual cross-lead knowledge distillation and training engine."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cardiodistill.training.metrics import (
    compute_multilabel_metrics,
    find_optimal_thresholds,
)


def set_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ConfidenceGatedDualKDLoss(nn.Module):
    """Multi-label BCE + confidence-gated response KD + cross-lead feature alignment."""

    def __init__(
        self,
        temperature: float = 2.0,
        lambda_resp: float = 1.0,
        lambda_feat: float = 0.5,
        use_confidence_gate: bool = True,
        gate_min: float = 0.2,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.lambda_resp = float(lambda_resp)
        self.lambda_feat = float(lambda_feat)
        self.use_confidence_gate = bool(use_confidence_gate)
        self.gate_min = float(gate_min)
        self.task_bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        student_logits: torch.Tensor,
        targets: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        proj_student_feat: torch.Tensor | None = None,
        teacher_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss_task = self.task_bce(student_logits, targets)
        total_loss = loss_task

        loss_resp_val = 0.0
        loss_feat_val = 0.0
        gate_mean_val = 1.0

        if teacher_logits is not None and (self.lambda_resp > 0.0 or self.lambda_feat > 0.0):
            t_logits = teacher_logits.detach()
            if self.use_confidence_gate:
                t_probs = torch.sigmoid(t_logits)
                disagreement = torch.mean(torch.abs(t_probs - targets), dim=1)
                gate = torch.clamp(1.0 - disagreement, min=self.gate_min, max=1.0)
            else:
                gate = torch.ones(student_logits.size(0), device=student_logits.device, dtype=student_logits.dtype)
            gate_mean_val = float(gate.mean().item())

            if self.lambda_resp > 0.0:
                t_soft = torch.sigmoid(t_logits / self.temperature)
                resp_per_elem = F.binary_cross_entropy_with_logits(
                    student_logits / self.temperature,
                    t_soft,
                    reduction="none",
                )
                resp_per_sample = (self.temperature ** 2) * resp_per_elem.mean(dim=1)
                loss_resp = (gate * resp_per_sample).mean()
                total_loss = total_loss + self.lambda_resp * loss_resp
                loss_resp_val = float(loss_resp.item())

            if self.lambda_feat > 0.0 and proj_student_feat is not None and teacher_feat is not None:
                p_norm = F.normalize(proj_student_feat, p=2, dim=-1)
                t_norm = F.normalize(teacher_feat.detach(), p=2, dim=-1)
                cos_loss = 1.0 - (p_norm * t_norm).sum(dim=-1)
                mse_loss = F.mse_loss(p_norm, t_norm, reduction="none").mean(dim=-1)
                feat_per_sample = cos_loss + mse_loss
                loss_feat = (gate * feat_per_sample).mean()
                total_loss = total_loss + self.lambda_feat * loss_feat
                loss_feat_val = float(loss_feat.item())

        stats = {
            "total": float(total_loss.item()),
            "task": float(loss_task.item()),
            "resp": loss_resp_val,
            "feat": loss_feat_val,
            "gate_mean": gate_mean_val,
        }
        return total_loss, stats


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float] | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return metrics, targets, and probabilities."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        y = batch[-1]
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(x)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    metrics = compute_multilabel_metrics(y_true, y_prob, thresholds=thresholds)
    return metrics, y_true, y_prob


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    checkpoint_path: str | Path,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    teacher_model: nn.Module | None = None,
    projector: nn.Module | None = None,
    kd_loss_fn: ConfidenceGatedDualKDLoss | None = None,
) -> dict[str, Any]:
    """Train a standalone or distilled ECG model with Fold-9 AUROC early stopping."""
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    if teacher_model is not None:
        teacher_model = teacher_model.to(device).eval()
        for param in teacher_model.parameters():
            param.requires_grad = False

    params = list(model.parameters())
    if projector is not None:
        projector = projector.to(device)
        params.extend(projector.parameters())

    if kd_loss_fn is None:
        kd_loss_fn = ConfidenceGatedDualKDLoss(lambda_resp=0.0, lambda_feat=0.0, use_confidence_gate=False)

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_auroc = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, float]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        if projector is not None:
            projector.train()

        running = {"total": 0.0, "task": 0.0, "resp": 0.0, "feat": 0.0, "gate_mean": 0.0}
        steps = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            if teacher_model is not None and len(batch) == 3:
                x_student, x_12lead, y = batch
                x_student = x_student.to(device, non_blocking=True)
                x_12lead = x_12lead.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
            else:
                x_student, y = batch[0], batch[-1]
                x_student = x_student.to(device, non_blocking=True)
                x_12lead = None
                y = y.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                if projector is not None and teacher_model is not None:
                    s_logits, s_feats = model(x_student, return_features=True)
                    proj_s = projector(s_feats["feat"])
                else:
                    s_logits = model(x_student)
                    proj_s = None

                if teacher_model is not None and x_12lead is not None:
                    with torch.no_grad():
                        t_logits, t_feats = teacher_model(x_12lead, return_features=True)
                        t_feat = t_feats["feat"]
                else:
                    t_logits, t_feat = None, None

                loss, stats = kd_loss_fn(
                    student_logits=s_logits,
                    targets=y,
                    teacher_logits=t_logits,
                    proj_student_feat=proj_s,
                    teacher_feat=t_feat,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            for k in running:
                running[k] += stats[k]
            steps += 1

        scheduler.step()
        val_metrics, _, _ = evaluate_model(model, val_loader, device)
        val_auroc = val_metrics["macro_auroc"]
        epoch_sec = time.perf_counter() - epoch_start

        epoch_record = {
            "epoch": epoch,
            "train_loss": running["total"] / max(steps, 1),
            "train_task": running["task"] / max(steps, 1),
            "train_resp": running["resp"] / max(steps, 1),
            "train_feat": running["feat"] / max(steps, 1),
            "gate_mean": running["gate_mean"] / max(steps, 1),
            "val_macro_auroc": val_auroc,
            "val_macro_auprc": val_metrics["macro_auprc"],
            "epoch_sec": epoch_sec,
        }
        history.append(epoch_record)

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_channels": model.in_channels,
                    "num_classes": model.num_classes,
                    "base_channels": model.base_channels,
                    "best_epoch": best_epoch,
                    "val_macro_auroc": best_val_auroc,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    total_train_sec = time.perf_counter() - train_start
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    best_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])

    val_metrics, y_val_true, y_val_prob = evaluate_model(model, val_loader, device)
    opt_thresholds = find_optimal_thresholds(y_val_true, y_val_prob)
    test_metrics, y_test_true, y_test_prob = evaluate_model(model, test_loader, device, thresholds=opt_thresholds)

    return {
        "best_epoch": best_epoch,
        "best_val_macro_auroc": best_val_auroc,
        "total_train_sec": total_train_sec,
        "peak_vram_mb": peak_vram_mb,
        "optimal_thresholds": opt_thresholds,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "checkpoint_path": str(ckpt_path),
        "test_y_true": y_test_true,
        "test_y_prob": y_test_prob,
    }
