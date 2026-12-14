<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="CardioDistill Animated Hero Banner" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><b>🇨🇳 简体中文主页</b></a> &nbsp;|&nbsp;
  <a href="README_en.md"><b>🇺🇸 English Documentation</b></a> &nbsp;|&nbsp;
  <a href="paper/102400225_邱青鹏_医学人工智能导论.docx"><b>📄 Course Paper (Word)</b></a> &nbsp;|&nbsp;
  <a href="docs/assets/cardiodistill-explainer-zh.mp4"><b>🎬 Narrated Video (02:22)</b></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.6%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX%20Runtime-WebAssembly-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime Web"/></a>
  <a href="https://github.com/qqp666/CardioDistill/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/Pytest-25%2F25%20Passed-28A745?style=for-the-badge&logo=githubactions&logoColor=white" alt="Tests 25/25"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License"/></a>
</p>

<p align="center">
  <a href="#video-walkthrough">🎬 Video Walkthrough</a> &nbsp;·&nbsp;
  <a href="#-key-innovations">💡 Innovations</a> &nbsp;·&nbsp;
  <a href="#-apple-liquid-glass-interactive-workbench">🖥️ Workbench Tour</a> &nbsp;·&nbsp;
  <a href="#-architecture--mathematical-formulation">📐 Architecture</a> &nbsp;·&nbsp;
  <a href="#-ptb-xl-patient-disjoint-benchmarks">📊 Benchmarks</a> &nbsp;·&nbsp;
  <a href="#-repository-tour-for-reviewers">🗂️ Reviewer Map</a> &nbsp;·&nbsp;
  <a href="#-quick-start--cli-usage">🚀 Quick Start</a>
</p>

---

> [!IMPORTANT]
> **Research & Non-Diagnostic Disclaimer**: CardioDistill is an open-source medical AI research and educational platform accompanying the *Introduction to Medical Artificial Intelligence* course paper [*Single-Lead ECG Screening and Offline Attribution via Confidence-Gated Cross-Lead Knowledge Distillation*](paper/102400225_邱青鹏_医学人工智能导论.docx). All probabilities and saliency maps reflect statistical neural network behavior on public ECG cohorts and **must never be used for real-world clinical diagnosis or patient management**.

## ⚡ 30-Second Executive Summary

Single-lead wearable ECGs (typically Lead I) face a structural spatial-modality gap compared to standard 12-lead clinical ECGs. **CardioDistill** distills spatiotemporal knowledge from a frozen 12-lead teacher (`2.97M` parameters) into a compact single-lead student (`0.74M` parameters) via **sample-wise confidence-gated dual distillation**, then exports self-contained `2.85 MB` (`2,914.4 KB`) ONNX models that run **100% locally in any browser via WebAssembly** with zero Python installation and support drag-and-drop **Apple Watch / Apple Health ECG CSV** analysis.

| Dimension | Verified Result | Impact |
| :--- | :--- | :--- |
| **Compression** | **`2,967,685` → `742,405` params (`-74.98%`)** | Teacher and projector discarded after training; zero edge overhead |
| **Latency** | **CPU `5.48 ms` (`2.04×` speedup) · Browser WASM `17.2–20.9 ms`** | Real-time edge inference and client-side privacy execution |
| **Distillation Stability** | **Macro-F1 `0.6172` · 3-Seed Variance `↓70.6%`** | Strongest 1L F1 with `±0.0005` AUROC standard deviation across seeds |
| **Attribution Parity** | **Closed-Form 1D Grad-CAM++ max diff `3.53e-5` (`< 5e-4`)** | Exact gradient-free attribution directly inside browser WebAssembly |
| **Real Wearable Data** | **Apple Watch `512 Hz` CSV + 10s Sliding Window** | Auto-detects metadata headers, European comma decimals & multi-lead CSVs |
| **Reproducibility** | **25/25 Pytest + CI + 300 DPI Figures + Course Paper** | Launches out of the box with zero PTB-XL download or Node.js setup |

---

<a id="video-walkthrough"></a>
## 🎬 Narrated & Edited Explainer Video (02:22 · Word-Synced Live Captions)

https://github.com/user-attachments/assets/8d766f89-70e3-4c15-a6ec-b871ecaef08a

<p align="center">
  <sub><b>🎬 1280×720 · 24fps · 02:22 · Chinese neural voiceover, word-level live karaoke captions &amp; ambient soundtrack · Repo backup: <a href="docs/assets/cardiodistill-explainer-zh.mp4"><code>docs/assets/cardiodistill-explainer-zh.mp4</code></a> · <a href="docs/assets/cardiodistill-explainer-zh.srt"><code>SRT Captions</code></a></b></sub>
</p>

### Chapter Timeline

| Ch. | Time | Duration | Highlight |
| :---: | :---: | :---: | :--- |
| **01** | `00:00 - 00:19` | `19.6s` | Animated ECG cold-open & wearable single-lead spatial gap |
| **02** | `00:19 - 00:36` | `16.5s` | Confidence-gated response + MLP feature distillation architecture (`g_i ∈ [0.2, 1.0]`) |
| **03** | `00:36 - 00:51` | `15.7s` | Live MonitorView: 60fps sweep, dual-tone 1D Grad-CAM++, Pan-Tompkins HR/SDNN, 12-lead toggle |
| **04** | `00:51 - 01:09` | `17.8s` | Optical-fiber distillation topology (`MI` confidence jump `63.5% → 94.4%`, `+30.9%`) |
| **05** | `01:09 - 01:26` | `17.3s` | `±0.2 dB` calibrated Noise Stress Lab & coaxial residual diff + high-freq boundary |
| **06** | `01:26 - 01:45` | `18.9s` | Pure-browser Offline ONNX WASM toggle + 30s `512 Hz` Apple Watch CSV 10s sliding window |
| **07** | `01:45 - 02:03` | `17.7s` | PTB-XL 3-seed benchmarks, `NoGate` / `Lead II` / `I+II` ablations & noise degradation |
| **08** | `02:03 - 02:22` | `18.9s` | `cardiodistill predict` CLI walkthrough, `25/25 Pytest`, and non-diagnostic disclaimer |

---

## 💡 Key Innovations

1. **Confidence-Gated Dual Cross-Lead KD (`ConfidenceGatedDualKDLoss`)**: Combines temperature-scaled multi-label sigmoid distillation (`τ = 2.0`) with training-only nonlinear MLP embedding alignment weighted by sample-wise teacher-label agreement $g_i \in [0.2, 1.0]$.
2. **Closed-Form Analytical 1D Grad-CAM++ in Browser WASM**: Derives exact Stage-4 gradients across GAP + GMP pooling so browser WebAssembly computes temporal heatmaps without autograd (`3.53e-5` max absolute error vs PyTorch, well under `< 5e-4`).
3. **Privacy-First Browser ONNX Runtime + Smart Apple Watch Importer**: Bundles `2.85 MB` (`2,914.4 KB`) `.onnx` models and lean `14.16 MB` WASM runtime (`ort-wasm-simd-threaded.wasm`), running in `17.2–20.9 ms` while parsing Apple Health `512 Hz` CSVs, 12-lead CSVs, and 2-column time-series with anti-aliased decimation.
4. **±0.2 dB Calibrated Noise Stress Testing**: Evaluates respiratory baseline wander, burst EMG, near-Nyquist 50 Hz interference, and combined artifacts with coaxial residual shading.

---

## 🖥️ Apple Liquid Glass Interactive Workbench

<p align="center">
  <img src="docs/assets/workbench-demo.gif" alt="CardioDistill Full Workbench Animated Tour" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-monitor.png" alt="Real-Time Monitor Cockpit" width="100%"/>
      <br/><sub><b>Monitor Cockpit</b>: 60fps sweep cursor, dual-tone 1D Grad-CAM++ light columns, and Pan-Tompkins BPM/RR/SDNN.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-12lead.png" alt="12-Lead Panorama" width="100%"/>
      <br/><sub><b>12-Lead Panorama</b>: Instant toggle between Lead I and synchronized I–V6 clinical traces.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-distill.png" alt="Cross-Lead Distillation Anatomy" width="100%"/>
      <br/><sub><b>Distillation Anatomy</b>: Attention-weighted optical-fiber topology & interactive class-focus attribution bars.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-noiselab.png" alt="Wearable Noise Stress Lab" width="100%"/>
      <br/><sub><b>Noise Stress Lab</b>: Coaxial overlay with hatched residual diff shading at 10 dB EMG and retention gauges.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/apple-watch-import.gif" alt="Apple Watch CSV Offline Import GIF" width="100%"/>
      <br/><sub><b>Apple Watch CSV Offline Import</b>: Auto-detects 512 Hz header, slides 10s window, runs local ONNX in <code>17.2 ms</code>.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/noise-stress-demo.gif" alt="Noise Stress Transitions GIF" width="100%"/>
      <br/><sub><b>Multi-Artifact Stress Sweep</b>: Real-time PyTorch switching across Baseline Wander, EMG Burst, and Combined noise.</sub>
    </td>
  </tr>
</table>

---

## 📐 Architecture & Mathematical Formulation

<p align="center">
  <img src="paper/figures/fig1_architecture.png" alt="CardioDistill Architecture Diagram" width="96%"/>
</p>

```mermaid
flowchart TB
    I["Patient-Disjoint PTB-XL (12×1000) / Apple Watch 512 Hz CSV (1×1000)"] --> T["Frozen 12L Teacher (2.97M)"]
    I --> S["Edge 1L Student (0.74M · 5.48 ms CPU · 2.85 MB ONNX)"]
    T --> G["Sample Confidence Gate g_i = clip(1 - |σ(z_T) - y|, 0.2, 1.0)"]
    G --> L["Dual Response + MLP Feature KD (Training Only)"]
    L -.-> S
    S --> W["FastAPI PyTorch / Browser Offline ONNX WASM + 1D Grad-CAM++"]
```

---

## 📊 PTB-XL Patient-Disjoint Benchmarks

Strict zero-overlap verification on **PTB-XL v1.0.3 (100 Hz)**: Train `17,084` records (`14,823` patients), Val `2,146` (`1,917` patients), Test `2,158` (`1,877` patients), **`patient_overlap = 0`**.

| Model (3 Seeds: 42, 1024, 2025) | Params | CPU Latency | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE ↓ | STTC AUROC | CD AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher-12L (Upper Bound)** | 2,967,685 | 11.17 ms | 0.9115 ± 0.0029 | 0.7812 ± 0.0018 | 0.7151 ± 0.0010 | 0.0330 ± 0.0091 | 0.9308 | 0.9239 |
| Student-1L-Base | 742,405 | 5.48 ms | 0.8347 ± 0.0017 | 0.6496 ± 0.0020 | 0.6130 ± 0.0065 | **0.0220 ± 0.0077** | 0.8775 | 0.8158 |
| Student-1L-RespKD | 742,405 | 5.48 ms | **0.8370 ± 0.0010** | **0.6513 ± 0.0030** | 0.6167 ± 0.0009 | 0.0453 ± 0.0101 | 0.8795 | **0.8235** |
| Student-1L-FeatKD | 742,405 | 5.48 ms | 0.8358 ± 0.0008 | 0.6498 ± 0.0030 | 0.6119 ± 0.0017 | 0.0267 ± 0.0045 | 0.8788 | 0.8222 |
| **CardioDistill-1L (Ours)** | **742,405** | **5.48 ms** | 0.8357 ± **0.0005** | 0.6489 ± 0.0016 | **0.6172 ± 0.0028** | 0.0427 ± 0.0181 | **0.8803** | 0.8216 |

<p align="center">
  <img src="paper/figures/fig2_main_comparison.png" alt="3-Seed Main Comparison" width="49%"/>
  <img src="paper/figures/fig3_roc_curves.png" alt="Fold-10 ROC Curves" width="49%"/>
</p>
<p align="center">
  <img src="paper/figures/fig4_ablation_leads.png" alt="Ablation and Lead Configurations" width="32%"/>
  <img src="paper/figures/fig5_noise_robustness.png" alt="Noise Robustness Curves" width="32%"/>
  <img src="paper/figures/fig6_waveform_attribution.png" alt="1D Grad-CAM++ Attribution" width="32%"/>
</p>

### Honest Boundaries & Key Findings

* **Three-seed variance & single-seed gate ablation**: Three seeds only coarsely estimate variance, so `0.001`-level AUROC gaps should not be over-interpreted. Removing confidence gating (`NoGate`, single seed) shifts `AUROC 0.8360 → 0.8349` and `F1 0.6183 → 0.6162` (`ECE 0.0480` vs `0.0512`, `STTC 0.8811` vs `0.8805`), within the magnitude of 3-seed variance — indicating a modest positive trend requiring multi-seed confirmation.
* **Single-lead ceiling vs `I + II` dual-lead hardware**: Lead I still trails the 12L teacher (`0.8357` vs `0.9115`, `~7.6` percentage points). Switching to Lead II improves overall discrimination while keeping `CD` flat (`0.8701` vs `0.8707`); adding a second orthogonal electrode (`I + II`, `0.8852–0.8856`) closes `~63%–64%` of the gap to the same-seed 12L teacher (`0.9148`).
* **Calibration & `5 dB` high-frequency noise limits**: Response KD raises calibration error (`ECE 0.0220 → 0.0427`, addressable via validation-set temperature scaling) and degrades faster than the baseline under `5 dB` near-Nyquist `50 Hz` (`0.8174 ± 0.0172` vs `0.8266 ± 0.0031`) and strong EMG bursts (`0.8249 ± 0.0056` vs `0.8272 ± 0.0010`), motivating pre-decimation notch filtering on `250–512 Hz` hardware and Noisy Student-style consistency distillation.
* **External cohort validation**: PTB-XL comes from European clinical resting ECGs; cross-center validation on independent cohorts (such as CPSC2018) and real wearable follow-up cohorts remains future work.

---

## 🗂️ Repository Tour for Reviewers

* [`paper/102400225_邱青鹏_医学人工智能导论.docx`](paper/102400225_邱青鹏_医学人工智能导论.docx) & [`paper/course_paper.md`](paper/course_paper.md) — Complete Chinese academic paper (*Single-Lead ECG Screening and Offline Attribution via Confidence-Gated Cross-Lead Knowledge Distillation*) with 4 three-line tables, 7 embedded figures, and 16 verified references.
* [`docs/assets/cardiodistill-explainer-zh.mp4`](docs/assets/cardiodistill-explainer-zh.mp4) & [`docs/assets/cardiodistill-explainer-zh.srt`](docs/assets/cardiodistill-explainer-zh.srt) — 02:22 narrated walkthrough video with word-synced live captions and companion SRT file.
* [`src/cardiodistill/`](src/cardiodistill) — Backbone, confidence-gated dual KD loss, analytical 1D Grad-CAM++, Pan-Tompkins metrics, calibrated noise injector, ECG file I/O, and CLI.
* [`backend/app.py`](backend/app.py) & [`frontend/`](frontend) — Dual-engine FastAPI + React/ONNX-WASM Liquid Glass workbench with pre-built `frontend/dist/`.
* [`tests/`](tests) — 25/25 passing unit, API, ONNX numerical parity (`< 1e-4` logits, `< 5e-4` Grad-CAM++), and parser tests.

---

## 🚀 Quick Start & CLI Usage

### 1. Pure-Browser Offline Mode (Zero Python Required)

```bash
cd frontend
npx vite preview --host 127.0.0.1 --port 4173
```

### 2. Full Workbench & CLI

```powershell
git clone https://github.com/qqp666/CardioDistill.git
cd CardioDistill
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"

# Launch FastAPI + React workbench on http://127.0.0.1:8000
powershell -ExecutionPolicy Bypass -File scripts/start_app.ps1

# Or screen an Apple Watch 512 Hz CSV via CLI
cardiodistill predict frontend/public/sample_apple_watch_ecg.csv --start-sec 5

# Run full test suite (25 passed)
pytest tests/test_core.py tests/test_api.py tests/test_onnx_and_io.py -q
```

---

## 📜 License & Citation

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
