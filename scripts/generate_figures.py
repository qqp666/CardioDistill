"""Generate 6 publication-quality 300 DPI figures from verified experimental outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from sklearn.metrics import auc, roc_curve

from cardiodistill import SUPERCLASSES
from cardiodistill.data.ptbxl import normalize_ecg
from cardiodistill.explain.gradcam1d import GradCAM1DPlusPlus
from cardiodistill.explain.signal_metrics import analyze_ecg_signal
from cardiodistill.models.multiscale_resnet1d import MultiScaleSEResNet1D

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

PALETTE = {
    "Teacher-12L": "#1E293B",
    "Student-1L-Base": "#94A3B8",
    "Student-1L-RespKD": "#38BDF8",
    "Student-1L-FeatKD": "#10B981",
    "CardioDistill-1L": "#DC2626",
}


def fig1_architecture(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str, tc: str = "#0F172A") -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=10, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8, color=tc)

    def arrow(x1: float, y1: float, x2: float, y2: float, col: str = "#475569", ls: str = "-") -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, linestyle=ls, shrinkA=2, shrinkB=2)
        )

    # Left inputs
    box(2, 33, 18, 10, "12 导联临床心电", "PTB-XL 100 Hz (12×1000)", "#F1F5F9", "#64748B")
    box(2, 9, 18, 10, "单导联 Lead I 提取", "可穿戴对齐输入 (1×1000)", "#EFF6FF", "#2563EB")

    # Backbones
    box(25, 32, 23, 12, "12 导联教师网络 (冻结)", "MultiScale SE-ResNet1D (2.97M)", "#1E293B", "#0F172A", "#FFFFFF")
    box(25, 8, 23, 12, "单导联学生网络 (可训练)", "MultiScale SE-ResNet1D (0.74M)", "#0F766E", "#115E59", "#FFFFFF")

    # Projector & Losses
    box(53, 21, 16, 8, "特征映射器 MLP", "仅训练期启用, 推理零开销", "#FEF3C7", "#D97706")
    box(53, 33, 18, 10, "响应蒸馏 + 置信门控", "Temperature Sigmoid KD", "#FEE2E2", "#DC2626")
    box(53, 8, 18, 9, "多标签任务损失", "BCEWithLogitsLoss", "#E0F2FE", "#0284C7")

    # Outputs
    box(76, 30, 21, 13, "双层蒸馏联合优化", "特征余弦+MSE对齐\n教师一致性门控权重", "#FFF1F2", "#E11D48")
    box(76, 8, 21, 14, "单导联推理与解释部署", "5 类风险概率预测\n1D Grad-CAM++ & R峰心率", "#ECFDF5", "#059669")

    arrow(20.6, 38, 24.4, 38)
    arrow(20.6, 14, 24.4, 14)
    arrow(48.6, 38, 52.4, 38, "#DC2626")
    arrow(48.6, 34, 61, 29.6, "#D97706", "--")
    arrow(48.6, 15.5, 52.4, 25, "#D97706")
    arrow(48.6, 12.5, 52.4, 12.5, "#0284C7")
    arrow(71.6, 38, 75.4, 38, "#E11D48")
    arrow(69.6, 25, 75.4, 33, "#E11D48")
    arrow(48.6, 10.5, 75.4, 15, "#059669")

    ax.text(50, 47.5, "CardioDistill 置信度门控双层跨导联知识蒸馏框架", ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig2_main_comparison(summary: dict[str, Any], out_dir: Path) -> None:
    models = ["Student-1L-Base", "Student-1L-RespKD", "Student-1L-FeatKD", "CardioDistill-1L", "Teacher-12L"]
    labels_cn = ["单导联基线", "仅响应蒸馏", "仅特征对齐", "CardioDistill(本文)", "12导联教师(上限)"]
    metrics_keys = ["Macro-AUROC", *SUPERCLASSES]

    x = np.arange(len(metrics_keys))
    width = 0.155

    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    for i, (m, lbl) in enumerate(zip(models, labels_cn)):
        stat = summary["main_comparison"][m]
        means = [stat["macro_auroc"]["mean"]] + [stat["per_class_auroc"][c]["mean"] for c in SUPERCLASSES]
        stds = [stat["macro_auroc"]["std"]] + [stat["per_class_auroc"][c]["std"] for c in SUPERCLASSES]
        offset = (i - 2) * width
        bars = ax.bar(
            x + offset, means, width, yerr=stds, capsize=2.5,
            label=lbl, color=PALETTE[m], edgecolor="white", linewidth=0.6,
            error_kw=dict(ecolor="#334155", lw=1.0),
        )
        if m in ("Student-1L-Base", "CardioDistill-1L"):
            for b, val in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.006, f"{val:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(["Macro-AUROC", "正常(NORM)", "心肌梗死(MI)", "ST/T改变(STTC)", "传导障碍(CD)", "心室肥厚(HYP)"], fontsize=10)
    ax.set_ylim(0.72, 0.99)
    ax.set_ylabel("PTB-XL Fold 10 测试集 AUROC", fontsize=10.5)
    ax.set_title("五类心电异常与宏平均 AUROC 三随机种子对比（均值 ± 标准差）", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_main_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig3_roc_curves(preds_dir: Path, out_dir: Path) -> None:
    specs = [
        ("student_1l_base_s42_test.npz", "单导联基线 (1L Base)", PALETTE["Student-1L-Base"], "--"),
        ("cardiodistill_1l_s42_test.npz", "CardioDistill (1L 本文)", PALETTE["CardioDistill-1L"], "-"),
        ("teacher_12l_s42_test.npz", "12 导联教师 (12L Teacher)", PALETTE["Teacher-12L"], ":"),
    ]
    loaded = [(label, color, ls, np.load(preds_dir / fname)) for fname, label, color, ls in specs]

    fig, axes = plt.subplots(1, 5, figsize=(15.0, 3.4), sharey=True)
    for c_idx, cls in enumerate(SUPERCLASSES):
        ax = axes[c_idx]
        for label, color, ls, npz in loaded:
            fpr, tpr, _ = roc_curve(npz["y_true"][:, c_idx], npz["y_prob"][:, c_idx])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linestyle=ls, lw=1.9, label=f"{label.split(' ')[0]} ({roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.0, ls="--")
        ax.set_title(f"{cls}", fontsize=11, fontweight="bold")
        ax.set_xlabel("假阳性率 (FPR)", fontsize=9)
        if c_idx == 0:
            ax.set_ylabel("真阳性率 (TPR)", fontsize=9.5)
        ax.grid(alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.85)

    fig.suptitle("PTB-XL Fold 10 测试集五大诊断超类 ROC 曲线对比（Seed=42）", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_roc_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig4_ablation_leads(summary: dict[str, Any], out_dir: Path) -> None:
    main = summary["main_comparison"]
    abl = summary["ablations_seed42"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    # Left: Component & hyperparameter ablation (Seed 42 / main comparison)
    import json as _json
    s42_base = _json.loads(Path("experiments/results/runs/student_1l_base_s42.json").read_text(encoding="utf-8"))["test_metrics"]["macro_auroc"]
    s42_resp = _json.loads(Path("experiments/results/runs/student_1l_respkd_s42.json").read_text(encoding="utf-8"))["test_metrics"]["macro_auroc"]
    s42_feat = _json.loads(Path("experiments/results/runs/student_1l_featkd_s42.json").read_text(encoding="utf-8"))["test_metrics"]["macro_auroc"]
    s42_kd = _json.loads(Path("experiments/results/runs/cardiodistill_1l_s42.json").read_text(encoding="utf-8"))["test_metrics"]["macro_auroc"]

    abl_names = ["1L基线", "仅响应KD", "仅特征KD", "无门控\n双层KD", "双层KD\n(τ=1)", "双层KD\n(τ=4)", "本文完整\n(τ=2+门控)"]
    abl_vals = [
        s42_base,
        s42_resp,
        s42_feat,
        abl["NoGate"]["macro_auroc"],
        abl["Temp-1.0"]["macro_auroc"],
        abl["Temp-4.0"]["macro_auroc"],
        s42_kd,
    ]
    colors = ["#94A3B8", "#38BDF8", "#10B981", "#F59E0B", "#FB923C", "#FB923C", "#DC2626"]
    bars = ax1.bar(abl_names, abl_vals, color=colors, width=0.58)
    for b, v in zip(bars, abl_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=8.3)
    ax1.set_ylim(min(abl_vals) - 0.025, max(abl_vals) + 0.015)
    ax1.set_ylabel("Macro-AUROC (Fold 10)", fontsize=10)
    ax1.set_title("(a) 蒸馏组件、门控机制与温度超参消融", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", ls="--", alpha=0.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Lead count & choice comparison
    s42_teacher = _json.loads(Path("experiments/results/runs/teacher_12l_s42.json").read_text(encoding="utf-8"))["test_metrics"]["macro_auroc"]
    lead_labels = ["单导联 I", "单导联 II", "双导联 (I+II)", "12 导联教师"]
    base_curve = [s42_base, abl["Lead-II-Base"]["macro_auroc"], abl["2-Lead-Base"]["macro_auroc"], s42_teacher]
    kd_curve = [s42_kd, abl["Lead-II-CardioDistill"]["macro_auroc"], abl["2-Lead-CardioDistill"]["macro_auroc"], s42_teacher]

    xl = np.arange(len(lead_labels))
    ax2.plot(xl[:3], base_curve[:3], marker="o", lw=2.0, color="#64748B", label="无蒸馏基线")
    ax2.plot(xl[:3], kd_curve[:3], marker="s", lw=2.2, color="#DC2626", label="CardioDistill 跨导联蒸馏")
    ax2.axhline(s42_teacher, color="#1E293B", ls="--", lw=1.6, label=f"12 导联教师上限 ({s42_teacher:.4f})")
    for i in range(3):
        ax2.text(xl[i], base_curve[i] - 0.006, f"{base_curve[i]:.4f}", ha="center", va="top", fontsize=8.3, color="#475569")
        ax2.text(xl[i], kd_curve[i] + 0.004, f"{kd_curve[i]:.4f}", ha="center", va="bottom", fontsize=8.3, color="#B91C1C", fontweight="bold")
    ax2.set_xticks(xl[:3])
    ax2.set_xticklabels(lead_labels[:3], fontsize=10)
    ax2.set_ylim(min(base_curve) - 0.02, s42_teacher + 0.015)
    ax2.set_ylabel("Macro-AUROC (Fold 10)", fontsize=10)
    ax2.set_title("(b) 不同导联配置下的跨导联蒸馏收益", fontsize=11, fontweight="bold")
    ax2.grid(alpha=0.3, ls="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_ablation_leads.png", bbox_inches="tight")
    plt.close(fig)


def fig5_noise_robustness(noise_data: dict[str, Any], out_dir: Path) -> None:
    noise_specs = [
        ("baseline_wander", "呼吸基线漂移 (Baseline Wander)"),
        ("emg", "肌电高频伪影 (EMG Burst)"),
        ("powerline_50hz", "工频窄带干扰 (50 Hz Near-Nyquist)"),
        ("combined", "多源复合干扰 (Combined Noise)"),
    ]
    snr_keys = ["clean", "20dB", "15dB", "10dB", "5dB"]
    snr_labels = ["Clean", "20 dB", "15 dB", "10 dB", "5 dB"]
    x = np.arange(len(snr_keys))

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharex=True, sharey=True)
    for ax, (nt, title) in zip(axes.ravel(), noise_specs):
        for model_key, label, col, marker in [
            ("student_1l_base", "单导联基线 (1L Base)", "#64748B", "o"),
            ("cardiodistill_1l", "CardioDistill (1L 本文)", "#DC2626", "s"),
        ]:
            means = np.array([noise_data[model_key][nt][k]["macro_auroc_mean"] for k in snr_keys])
            stds = np.array([noise_data[model_key][nt][k]["macro_auroc_std"] for k in snr_keys])
            ax.plot(x, means, marker=marker, lw=2.1, color=col, label=label)
            ax.fill_between(x, means - stds, means + stds, color=col, alpha=0.14)
            for xi, m in zip(x, means):
                dy = 0.008 if model_key == "cardiodistill_1l" else -0.015
                ax.text(xi, m + dy, f"{m:.3f}", ha="center", va="center", fontsize=7.8, color=col)

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.3, ls="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(snr_labels, fontsize=9.5)

    axes[0, 0].set_ylabel("Macro-AUROC (3-Seed Mean ± Std)", fontsize=10)
    axes[1, 0].set_ylabel("Macro-AUROC (3-Seed Mean ± Std)", fontsize=10)
    axes[0, 1].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("四类可穿戴生理噪声不同信噪比下的鲁棒性退化对比", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_noise_robustness.png", bbox_inches="tight")
    plt.close(fig)


def fig6_waveform_attribution(out_dir: Path) -> None:
    cases_path = Path("demo_assets/cases.json")
    cases = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    device = torch.device("cpu")

    def load_m(p: str) -> MultiScaleSEResNet1D:
        ck = torch.load(p, map_location=device, weights_only=True)
        m = MultiScaleSEResNet1D(int(ck["in_channels"]), int(ck["num_classes"]), int(ck["base_channels"]))
        m.load_state_dict(ck["model_state_dict"])
        m.eval()
        return m

    teacher = load_m("checkpoints/teacher_12l.pt")
    base_1l = load_m("checkpoints/student_1l_baseline.pt")
    kd_1l = load_m("checkpoints/student_1l_cardiodistill.pt")
    cam = GradCAM1DPlusPlus(kd_1l)

    picked = []
    for target_gt in ("MI", "STTC", "CD"):
        for c in cases:
            if c["ground_truth"] == [target_gt]:
                picked.append((target_gt, c))
                break

    fig, axes = plt.subplots(len(picked), 1, figsize=(12.2, 7.6), sharex=True)
    if len(picked) == 1:
        axes = [axes]

    t = np.arange(1000) / 100.0
    for ax, (gt, c) in zip(axes, picked):
        cls_idx = SUPERCLASSES.index(gt)
        sig12 = np.asarray(c["signals_12lead"], dtype=np.float32)
        norm12 = normalize_ecg(sig12)
        x12 = torch.from_numpy(norm12).unsqueeze(0)
        x1 = x12[:, 0:1, :]

        with torch.no_grad():
            p_t = float(torch.sigmoid(teacher(x12))[0, cls_idx])
            p_b = float(torch.sigmoid(base_1l(x1))[0, cls_idx])
            p_k = float(torch.sigmoid(kd_1l(x1))[0, cls_idx])

        heat = cam.compute(x1, cls_idx)
        phys = analyze_ecg_signal(sig12[0], fs=100)
        lead1 = norm12[0]

        # Plot Grad-CAM++ background ribbon
        y_min, y_max = float(lead1.min()) - 0.5, float(lead1.max()) + 0.7
        ax.imshow(
            heat[None, :],
            aspect="auto",
            cmap="Reds",
            alpha=0.45,
            extent=[0.0, 10.0, y_min, y_max],
            vmin=0.0,
            vmax=1.0,
        )
        ax.plot(t, lead1, color="#0F172A", lw=1.15, label="Lead I 标准化波形")
        if phys["r_peaks"]:
            rp = np.asarray(phys["r_peaks"], dtype=int)
            ax.scatter(t[rp], lead1[rp], color="#0284C7", s=16, zorder=4, label="R 峰")

        ax.set_ylim(y_min, y_max)
        ax.set_ylabel("幅值 (z)", fontsize=9.5)
        ax.set_title(
            f"{c['case_id']} (真实标签: {gt}, 心率 {phys['heart_rate_bpm']} BPM)  |  "
            f"1L基线={p_b:.3f}  →  CardioDistill 1L={p_k:.3f}  (12L教师={p_t:.3f})",
            fontsize=10,
            fontweight="bold",
            loc="left",
        )
        ax.grid(alpha=0.25, ls=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("时间 (秒)", fontsize=10)
    fig.suptitle("典型异常心电病例 Lead I 波形与 1D Grad-CAM++ 异常区间归因示例", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_waveform_attribution.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    out_dir = Path("paper/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path("experiments/results/summary.json").read_text(encoding="utf-8"))
    noise_data = json.loads(Path("experiments/results/noise_robustness.json").read_text(encoding="utf-8"))

    fig1_architecture(out_dir)
    fig2_main_comparison(summary, out_dir)
    fig3_roc_curves(Path("experiments/results/preds"), out_dir)
    fig4_ablation_leads(summary, out_dir)
    fig5_noise_robustness(noise_data, out_dir)
    fig6_waveform_attribution(out_dir)
    print("[figures] Generated 6 high-res 300 DPI PNG figures in paper/figures/")


if __name__ == "__main__":
    main()
