"""1D Grad-CAM++ temporal attribution for single-lead ECG waveform explanation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM1DPlusPlus:
    """Compute 1D Grad-CAM++ saliency maps over the final convolutional feature map."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        if target_layer is None:
            if not hasattr(model, "stage4"):
                raise ValueError("Model must expose `.stage4` or pass `target_layer` explicitly.")
            target_layer = model.stage4
        self.target_layer = target_layer

    def compute(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        """Return a [0, 1] temporal attribution curve aligned to input length.

        Args:
            x: Single ECG input tensor of shape ``(1, C, L)`` or ``(C, L)``.
            class_idx: Target diagnostic superclass index.
        """
        if x.ndim == 2:
            x_in = x.unsqueeze(0)
        elif x.ndim == 3 and x.shape[0] == 1:
            x_in = x
        else:
            raise ValueError(f"Expected shape (C, L) or (1, C, L), got {tuple(x.shape)}")

        device = next(self.model.parameters()).device
        x_in = x_in.to(device).detach().requires_grad_(True)
        was_training = self.model.training
        self.model.eval()

        captured: list[torch.Tensor] = []

        def _forward_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            captured.append(output)

        handle = self.target_layer.register_forward_hook(_forward_hook)
        try:
            with torch.enable_grad():
                logits = self.model(x_in)
                if not captured:
                    raise RuntimeError("Target layer hook did not capture activations.")
                activations = captured[0]
                score = logits[0, int(class_idx)]
                grads = torch.autograd.grad(score, activations, retain_graph=False, allow_unused=True)[0]

            if grads is None:
                return np.zeros(x_in.shape[-1], dtype=np.float32)

            act = activations.detach()
            grad = grads.detach()
            grad2 = grad.pow(2)
            grad3 = grad.pow(3)
            denom = 2.0 * grad2 + torch.sum(act * grad3, dim=-1, keepdim=True) + 1e-8
            alpha = grad2 / denom
            alpha = torch.where(grad != 0, alpha, torch.zeros_like(alpha))

            weights = torch.sum(alpha * F.relu(grad), dim=-1, keepdim=True)
            cam = F.relu(torch.sum(weights * act, dim=1, keepdim=True))
            cam_interp = F.interpolate(cam, size=x_in.shape[-1], mode="linear", align_corners=False)
            cam_1d = cam_interp.squeeze().float().cpu().numpy()
        finally:
            handle.remove()
            if was_training:
                self.model.train()

        cam_1d = np.nan_to_num(cam_1d, nan=0.0, posinf=0.0, neginf=0.0)
        max_val = float(cam_1d.max())
        if max_val > 1e-8:
            cam_1d = cam_1d / max_val
        else:
            cam_1d = np.zeros_like(cam_1d, dtype=np.float32)
        return np.clip(cam_1d, 0.0, 1.0).astype(np.float32)


def analytical_gradcam1d_pp(
    stage4_map: np.ndarray,
    classifier_weight: np.ndarray,
    class_idx: int,
    target_len: int = 1000,
) -> np.ndarray:
    """Closed-form 1D Grad-CAM++ exact equivalent for global avg+max pooled Stage4 features."""
    act = np.asarray(stage4_map, dtype=np.float64)
    if act.ndim == 3:
        act = act[0]
    channels, time_steps = act.shape
    w_row = np.asarray(classifier_weight, dtype=np.float64)[int(class_idx)]
    w_avg = w_row[:channels]
    w_max = w_row[channels : 2 * channels]

    grad = np.broadcast_to((w_avg / float(time_steps))[:, None], (channels, time_steps)).copy()
    argmax_idx = np.argmax(act, axis=1)
    grad[np.arange(channels), argmax_idx] += w_max

    grad2 = grad * grad
    grad3 = grad2 * grad
    denom = 2.0 * grad2 + np.sum(act * grad3, axis=1, keepdims=True) + 1e-8
    alpha = np.where(grad != 0.0, grad2 / denom, 0.0)
    weights = np.sum(alpha * np.maximum(grad, 0.0), axis=1, keepdims=True)
    cam = np.maximum(np.sum(weights * act, axis=0), 0.0)

    scale = float(time_steps) / float(target_len)
    out = np.empty(target_len, dtype=np.float64)
    for i in range(target_len):
        rx = (i + 0.5) * scale - 0.5
        if rx <= 0.0:
            out[i] = cam[0]
        elif rx >= time_steps - 1:
            out[i] = cam[time_steps - 1]
        else:
            i0 = int(np.floor(rx))
            frac = rx - i0
            out[i] = (1.0 - frac) * cam[i0] + frac * cam[i0 + 1]

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    max_val = float(out.max())
    if max_val > 1e-8:
        out = out / max_val
    else:
        out = np.zeros_like(out)
    return np.clip(out, 0.0, 1.0).astype(np.float32)
