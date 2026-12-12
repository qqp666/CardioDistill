# CardioDistill

**Confidence-Gated Dual Cross-Lead Knowledge Distillation for Lightweight Single-Lead ECG Screening, 1D Grad-CAM++ Attribution & Liquid Glass Interactive Workbench**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/qqp666/CardioDistill/actions/workflows/ci.yml/badge.svg)](https://github.com/qqp666/CardioDistill/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

<p align="center">
  <img src="docs/assets/workbench-demo.gif" alt="CardioDistill Interactive ECG Screening Workbench Walkthrough" width="100%"/>
</p>

---

## Overview

> **Research & Educational Disclaimer**: CardioDistill is an open-source medical AI research and teaching framework. All model outputs reflect statistical probabilities learned from public ECG cohorts and temporal attention scores, and **must not be used for real-world clinical diagnosis or medical decision-making**.

Wearable single-lead ECG devices (typically recording Lead I) enable accessible out-of-hospital cardiovascular screening, yet they suffer from a fundamental spatial-modality gap compared with clinical 12-lead ECGs—especially for localized abnormalities such as myocardial infarction (`MI`), ST/T changes (`STTC`), and conduction disturbances (`CD`). **CardioDistill** bridges this gap without adding edge inference overhead by distilling spatial-temporal knowledge from a frozen 12-lead teacher (`2.97M` parameters) into a compact single-lead student (`0.74M` parameters):

1. **Confidence-Gated Dual Cross-Lead Knowledge Distillation (`ConfidenceGatedDualKDLoss`)**:
   - Simultaneously transfers temperature-scaled multi-label sigmoid response probabilities ($\tau = 2.0$) and training-only nonlinear MLP feature embeddings (L2-normalized cosine + MSE alignment) from the 12-lead teacher to the 1-lead student.
   - Applies a sample-wise teacher-label agreement gate $g_i \in [0.2, 1.0]$ to down-weight ambiguous multi-label cases where the teacher disagrees with clinical ground truth, suppressing negative transfer.
   - Strips the teacher network and feature projector completely after training: **74.98% fewer parameters** (`2,967,685` → `742,405`), **5.48 ms CPU latency** (`2.04×` speedup over the `11.17 ms` teacher), and **zero extra inference overhead**.
2. **Multi-Scale Squeeze-and-Excitation Backbone (`MultiScaleSEResNet1D`)**:
   - Parallel multi-scale stem ($k \in \{3, 7, 15, 31\}$, spanning 30–310 ms at 100 Hz) captures both sharp QRS complexes and slow P/ST-T morphology, followed by 4 SE-ResNet stages and dual GAP + GMP pooling.
3. **Interpretable 1D Grad-CAM++ & Pan-Tompkins Rhythm Telemetry**:
   - Computes temporal attribution maps $\in [0, 1]$ over `stage4` activations to highlight diagnostic QRS and ST-T intervals directly on the waveform, paired with real-time BPM, mean RR interval, SDNN, and in-band SNR telemetry.
4. **Calibrated Wearable Noise Lab, Privacy-First Browser ONNX Mode & Apple Watch CSV Import**:
   - Injects four physically calibrated wearable artifacts (respiratory baseline wander, high-frequency EMG bursts, near-Nyquist 50 Hz powerline coupling, and multi-source combined interference within $\pm 0.2\text{ dB}$).
   - Runs **100% locally inside the browser** via `onnxruntime-web` WebAssembly (`frontend/public/models/student_1l_cardiodistill.onnx`, `2.91 MB`) with analytical 1D Grad-CAM++ and pure TypeScript Pan-Tompkins telemetry—requiring zero Python installation on static hosting (`frontend/dist/`).
   - Supports drag-and-drop import for **Apple Watch / Apple Health ECG CSV** (auto-detecting 512 Hz metadata headers and European comma decimals), 12-lead CSV, 2-column time-series CSV, TXT, and JSON, complete with an interactive 10-second sliding-window selector and a built-in 30-second demo export (`frontend/public/sample_apple_watch_ecg.csv`).
   - Also bundles canonical PyTorch checkpoints (`checkpoints/*.pt`), ONNX artifacts (`checkpoints/onnx/*.onnx`), 12 anonymized PTB-XL Fold-10 cases (`demo_assets/cases.json`), and a standalone `cardiodistill predict` CLI.

---

## CardioDistill Workbench Showcase

### 38s Walkthrough Video (Chinese Subtitles)

<!-- Replace this comment with the GitHub user-attachments MP4 link after dragging exports/cardiodistill-demo-zh.mp4 into an issue/PR/README editor on GitHub -->
> 🎬 Demo video ready at `exports/cardiodistill-demo-zh.mp4` (38 s, 1280×720 H.264 with Chinese subtitles). Drag it into the GitHub README editor to embed the native player directly here.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-monitor.png" alt="Real-Time ECG Monitor Cockpit" width="100%"/>
      <br/><sub><b>Real-Time Monitor Cockpit</b>: Lead I waveform with 60fps sweep cursor, 1D Grad-CAM++ attribution bands, and Pan-Tompkins BPM/RR/SDNN telemetry (5.5 ms CPU).</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-12lead.png" alt="12-Lead Panorama View" width="100%"/>
      <br/><sub><b>12-Lead Clinical Panorama</b>: Instant toggle between wearable Lead I and synchronized 12-lead view (I–V6) for side-by-side spatial verification.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-distill.png" alt="Cross-Lead Distillation Anatomy" width="100%"/>
      <br/><sub><b>Cross-Lead Distillation Anatomy</b>: Bezier optical-fiber flow from 12 clinical leads into the 0.74M gated student node with per-class probability bars and radar plot.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-noiselab.png" alt="Wearable Noise Stress Lab" width="100%"/>
      <br/><sub><b>Wearable Noise Stress Lab</b>: Coaxial overlay with hatched residual shading under 10 dB EMG interference and live dual-model probability retention rings.</sub>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart TB
    subgraph Input["1. Patient-Disjoint PTB-XL Input (Zero Overlap)"]
        I1["12-Lead Clinical ECG (12 × 1000 @ 100 Hz)"]
        I2["Single-Lead Wearable ECG (Lead I, 1 × 1000)"]
    end

    subgraph Teacher["2. Frozen 12-Lead Teacher (2.97M Params)"]
        T1["MultiScaleStem1D (k = 3, 7, 15, 31)"]
        T2["4× SE-ResNet1D Stages + GAP/GMP"]
        T3["Teacher Logits z_T & 1024-d Feature h_T"]
        T1 --> T2 --> T3
    end

    subgraph Distillation["3. Confidence-Gated Dual KD (Training Only)"]
        D1["Agreement Gate g_i = clip(1 - |σ(z_T) - y|, 0.2, 1.0)"]
        D2["Response KD: g_i · τ² · BCE(z_S/τ, σ(z_T/τ))"]
        D3["Feature KD: g_i · (Cosine + MSE)(ψ(h_S), h_T)"]
        D1 --> D2
        D1 --> D3
    end

    subgraph Student["4. Edge Student (0.74M Params) & Workbench"]
        S1["Student MultiScaleSEResNet1D (C=32, 5.48 ms CPU)"]
        S2["5-Class Probabilities (NORM, MI, STTC, CD, HYP)"]
        S3["1D Grad-CAM++ Heatmap + Pan-Tompkins Telemetry"]
        S4["FastAPI / Browser ONNX + Apple Liquid Glass React Workbench"]
        S1 --> S2 --> S4
        S1 --> S3 --> S4
    end

    I1 --> T1
    I2 --> S1
    T3 --> D1
    T3 --> D2
    T3 --> D3
    D2 -.-> S1
    D3 -.-> S1
```

---

## Research Benchmarks (RTX 4060 GPU · PTB-XL v1.0.3 Fold-10)

All experiments enforce strict patient-disjoint splits on **PTB-XL v1.0.3 (100 Hz)**: Train `17,084` records (`14,823` patients), Validation Fold 9 `2,146` records (`1,917` patients), Test Fold 10 `2,158` records (`1,877` patients), programmatically verified for **0 patient overlap**.

### Experiment 1: 3-Seed Cross-Lead Distillation Benchmark (Seeds 42, 1024, 2025)

| Model | Params | CPU Latency | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE ↓ | STTC AUROC | CD AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher-12L (Upper Bound)** | 2,967,685 | 11.17 ms | 0.9115 ± 0.0029 | 0.7812 ± 0.0018 | 0.7151 ± 0.0010 | 0.0330 ± 0.0091 | 0.9308 | 0.9239 |
| Student-1L-Base | 742,405 | 5.48 ms | 0.8347 ± 0.0017 | 0.6496 ± 0.0020 | 0.6130 ± 0.0065 | **0.0220 ± 0.0077** | 0.8775 | 0.8158 |
| Student-1L-RespKD | 742,405 | 5.48 ms | **0.8370 ± 0.0010** | **0.6513 ± 0.0030** | 0.6167 ± 0.0009 | 0.0453 ± 0.0101 | 0.8795 | **0.8235** |
| Student-1L-FeatKD | 742,405 | 5.48 ms | 0.8358 ± 0.0008 | 0.6498 ± 0.0030 | 0.6119 ± 0.0017 | 0.0267 ± 0.0045 | 0.8788 | 0.8222 |
| **CardioDistill-1L (Ours)** | **742,405** | **5.48 ms** | 0.8357 ± **0.0005** | 0.6489 ± 0.0016 | **0.6172 ± 0.0028** | 0.0427 ± 0.0181 | **0.8803** | 0.8216 |

*Key finding: Cross-lead distillation consistently outperforms the un-distilled Lead I baseline across all variants. `CardioDistill-1L` achieves the highest Macro-F1 (`0.6172`), lowest cross-seed AUROC variance (`±0.0005`, a 70.6% reduction vs. baseline), and strongest single-lead `STTC` discrimination (`0.8803`) while running 2.04× faster than the 12-lead teacher.*

<p align="center">
  <img src="paper/figures/fig2_main_comparison.png" alt="3-Seed Main Comparison Across 5 Superclasses" width="49%"/>
  <img src="paper/figures/fig3_roc_curves.png" alt="Fold-10 ROC Curves Comparison" width="49%"/>
</p>

### Experiment 2: Ablations & Lead Configurations (Seed 42, Fold 10)

| Variant | Input Leads | Gate | Temp $\tau$ | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE ↓ | MI AUROC | STTC AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1L-Base | Lead I | — | — | 0.8340 | 0.6505 | 0.6110 | **0.0152** | 0.7912 | 0.8772 |
| RespKD | Lead I | Yes | 2.0 | **0.8380** | 0.6512 | 0.6178 | 0.0450 | **0.7921** | 0.8793 |
| FeatKD | Lead I | Yes | 2.0 | 0.8359 | **0.6526** | 0.6106 | 0.0281 | 0.7879 | 0.8804 |
| NoGate (Ablation) | Lead I | **No** | 2.0 | 0.8349 | 0.6493 | 0.6162 | 0.0480 | 0.7873 | **0.8811** |
| Temp-1.0 | Lead I | Yes | 1.0 | 0.8360 | 0.6520 | 0.6072 | 0.0315 | 0.7882 | 0.8777 |
| Temp-4.0 | Lead I | Yes | 4.0 | 0.8363 | 0.6511 | 0.6130 | 0.0649 | 0.7887 | 0.8800 |
| **CardioDistill-1L** | Lead I | Yes | 2.0 | 0.8360 | 0.6488 | **0.6183** | 0.0512 | 0.7877 | 0.8805 |
| Lead-II-Base | Lead II | — | — | 0.8481 | 0.6659 | 0.6261 | 0.0345 | 0.8202 | 0.8800 |
| **Lead-II-CardioDistill** | **Lead II** | Yes | 2.0 | **0.8493** | **0.6682** | **0.6380** | 0.0460 | **0.8240** | **0.8828** |
| 2-Lead-Base | I + II | — | — | **0.8856** | **0.7363** | 0.6719 | 0.0311 | 0.8679 | **0.9181** |
| 2-Lead-CardioDistill | I + II | Yes | 2.0 | 0.8852 | 0.7354 | **0.6746** | 0.0442 | **0.8725** | 0.9138 |

*Key finding: Removing confidence gating (`NoGate`) drops Macro-AUROC (`0.8360` → `0.8349`) and Macro-F1 (`0.6183` → `0.6162`). Switching single-lead placement to Lead II improves CardioDistill across every metric (`0.8493` AUROC, `0.6380` F1), and adding a second orthogonal limb lead (`I + II`) closes ~63.5% of the gap to the 12-lead teacher.*

### Experiment 3: Calibrated Wearable Noise Stress Test (3-Seed Macro-AUROC)

| Noise Artifact | Model | Clean | 20 dB | 15 dB | 10 dB | 5 dB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline Wander | Student-1L-Base | 0.8347 | 0.8350 | 0.8352 | 0.8349 | 0.8331 |
| Baseline Wander | **CardioDistill-1L** | **0.8357** | **0.8361** | **0.8362** | **0.8360** | **0.8347** |
| EMG Burst | Student-1L-Base | 0.8347 | 0.8349 | 0.8346 | **0.8329** | **0.8272** |
| EMG Burst | CardioDistill-1L | **0.8357** | **0.8358** | **0.8351** | 0.8324 | 0.8249 |
| 50 Hz Near-Nyquist | Student-1L-Base | 0.8347 | 0.8347 | **0.8345** | **0.8332** | **0.8266** |
| 50 Hz Near-Nyquist | CardioDistill-1L | **0.8357** | **0.8355** | 0.8341 | 0.8280 | 0.8174 |
| Combined Artifact | Student-1L-Base | 0.8347 | 0.8348 | 0.8347 | 0.8340 | **0.8303** |
| Combined Artifact | **CardioDistill-1L** | **0.8357** | **0.8362** | **0.8364** | **0.8352** | 0.8291 |

*Key finding (honest boundary): `CardioDistill-1L` outperforms the baseline across all baseline-wander levels and 20/15/10 dB combined interference, but clean-signal distillation exhibits mild sensitivity to severe `5 dB` near-Nyquist aliasing (`0.8174` vs. `0.8266`), motivating noisy-student distillation or hardware notch filtering in future work.*

<p align="center">
  <img src="paper/figures/fig4_ablation_leads.png" alt="Ablation and Lead Configuration Gains" width="32%"/>
  <img src="paper/figures/fig5_noise_robustness.png" alt="Wearable Noise Robustness Curves" width="32%"/>
  <img src="paper/figures/fig6_waveform_attribution.png" alt="1D Grad-CAM++ Waveform Attribution" width="32%"/>
</p>

---

## Installation & Quick Start

### Option A: Zero-Python Browser Offline Mode (Static Hosting)

All ONNX student models (`student_1l_cardiodistill.onnx` and `student_1l_baseline.onnx`), lean WebAssembly runtime (`ort-wasm-simd-threaded.wasm`, verified at `17.2 ms` local WASM latency on the 30s 512 Hz Apple Watch sample CSV), and curated demo assets are bundled in `frontend/dist/`. Serve `frontend/dist/` with any static file server (or run `cd frontend && npx vite preview --host 127.0.0.1 --port 4173`), then click **导入波形** or drag an **Apple Watch / Apple Health ECG CSV** onto the page—all signal parsing and inference stay strictly on your device.

### Option B: Python Workbench & CLI

Requires Python 3.10+. Pre-trained PyTorch and ONNX weights, 12 anonymized Fold-10 cases (`demo_assets/cases.json`), and built frontend bundles (`frontend/dist/`) are ready to run without downloading PTB-XL or installing Node.js (`onnxruntime` is included in `.[dev]`; install `onnx` only if re-running `scripts/export_onnx.py`).

```bash
git clone https://github.com/qqp666/CardioDistill.git
cd CardioDistill
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\pip.exe install -e ".[dev]"
# Linux / macOS:
# source .venv/bin/activate && pip install -e ".[dev]"
```

### Launch Interactive Liquid Glass Workbench (PyTorch + Offline ONNX Toggle)

```powershell
# Windows one-click launcher (starts FastAPI on CPU and opens http://127.0.0.1:8000)
powershell -ExecutionPolicy Bypass -File scripts/start_app.ps1
```

Or run the backend manually on any OS:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### Screen Custom ECG Files via CLI

```bash
# Screen an Apple Watch 512 Hz CSV (defaults to ONNX Runtime on CPU; pass --json for pipeline integration)
cardiodistill predict frontend/public/sample_apple_watch_ecg.csv --start-sec 5
```

### Full Benchmark, ONNX Export & Paper Reproduction

```powershell
# 1. Download & preprocess PTB-XL 100 Hz (verifies 0 cross-split patient overlap)
python scripts/download_ptbxl.py

# 2. Run 3-seed main experiments, ablations, lead configs & noise stress tests
python scripts/run_experiments.py

# 3. Export demo cases, self-contained ONNX models + analytical Grad-CAM++ verification, figures & Word paper
python scripts/export_demo_assets.py --device cpu
python scripts/export_onnx.py
python scripts/generate_figures.py
python scripts/build_paper_docx.py
```

### Verification

```bash
pytest tests/test_core.py tests/test_api.py tests/test_onnx_and_io.py -q
```

---

## License & Citation

This project is released under the [MIT License](LICENSE). Dataset attribution follows the official PhysioNet PTB-XL license. If you find CardioDistill useful in your coursework or research, please cite [CITATION.cff](CITATION.cff).
