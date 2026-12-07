"""Multi-scale Squeeze-and-Excitation 1D ResNet for 12-lead and single-lead ECG."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D temporal feature maps."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.GELU(),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=-1)
        scale = self.fc(scale).unsqueeze(-1)
        return x * scale


class MultiScaleStem1D(nn.Module):
    """Four-branch parallel 1D stem capturing narrow QRS and broad ST-T morphology."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if out_channels % 4 != 0:
            raise ValueError(f"out_channels ({out_channels}) must be divisible by 4")
        branch_ch = out_channels // 4
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(in_channels, branch_ch, kernel_size=k, padding=k // 2, bias=False)
                for k in (3, 7, 15, 31)
            ]
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [branch(x) for branch in self.branches]
        return self.act(self.bn(torch.cat(feats, dim=1)))


class ResBlock1D(nn.Module):
    """Residual 1D convolution block with Squeeze-and-Excitation recalibration."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


class MultiScaleSEResNet1D(nn.Module):
    """Multi-scale SE-ResNet-1D backbone supporting 12-lead teacher and 1/2-lead students."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 5,
        base_channels: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = MultiScaleStem1D(in_channels, c1)
        self.stage1 = ResBlock1D(c1, c1, kernel_size=7, stride=1, dropout=dropout * 0.5)
        self.stage2 = ResBlock1D(c1, c2, kernel_size=7, stride=2, dropout=dropout * 0.5)
        self.stage3 = ResBlock1D(c2, c3, kernel_size=5, stride=2, dropout=dropout)
        self.stage4 = ResBlock1D(c3, c4, kernel_size=5, stride=2, dropout=dropout)

        self.feature_dim = c4 * 2
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        stage4_map = self.stage4(x)

        avg_pool = F.adaptive_avg_pool1d(stage4_map, 1).squeeze(-1)
        max_pool = F.adaptive_max_pool1d(stage4_map, 1).squeeze(-1)
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        logits = self.classifier(self.head_drop(pooled))

        if return_features:
            return logits, {"feat": pooled, "stage4": stage4_map}
        return logits


class FeatureProjector(nn.Module):
    """Training-only MLP projector mapping student embeddings to 12-lead teacher space."""

    def __init__(self, student_dim: int, teacher_dim: int) -> None:
        super().__init__()
        hidden = max(student_dim, teacher_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(student_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, teacher_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
