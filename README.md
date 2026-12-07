# CardioDistill · 基于置信度门控双层跨导联知识蒸馏的单导联心电筛查与波形归因

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2Bcu124-EE4C2C.svg)](pyproject.toml)

> **教学科研演示与非临床诊断声明**：本项目为《医学人工智能导论》课程研究工程，所有输出均反映模型在公开数据上的统计拟合概率与波形时间关注度，**严禁用于任何真实临床医疗诊断或治疗决策**。

---

## English Overview

**CardioDistill** is an open-source, reproducible medical AI research framework and interactive screening workbench addressing the spatial-modality gap between clinical 12-lead ECG and wearable single-lead (Lead I) monitoring.

- **Core Innovation**: A **Confidence-Gated Dual Cross-Lead Knowledge Distillation** objective (`ConfidenceGatedDualKDLoss`) built on a shared `MultiScaleSEResNet1D` backbone (`2.97M` 12-lead Teacher → `0.74M` 1-lead Student, **74.98% parameter reduction**, **5.48 ms CPU latency** vs. 11.17 ms teacher, **zero extra inference overhead**).
- **Zero-Dataset Quick Start**: Pre-trained canonical checkpoints (`checkpoints/`) and 12 anonymized Fold-10 PTB-XL cases (`demo_assets/cases.json`) are bundled so reviewers and instructors can launch the full **Apple Liquid Glass 3D** FastAPI + React workbench without downloading the dataset.

---

## 1. 核心创新与系统亮点

1. **置信度门控双层跨导联知识蒸馏**：
   - 在 **PTB-XL v1.0.3 (100 Hz)** 严格患者互斥数据集（Train 17,084 / Val 2,146 / Fold-10 Test 2,158，**跨集合患者重叠严格为 0**）上训练 12 导联教师模型。
   - 同时通过 **温度缩放多标签 Sigmoid 响应蒸馏** 与 **训练期专用非线性 MLP 特征空间对齐（L2 归一化余弦 + MSE）** 指导单导联 Lead I 学生模型，推理期完全移除映射器与教师网络。
   - 根据教师预测与真实多标签的一致性构建 **样本级置信门控权重** $g_i \in [0.2, 1.0]$，抑制难分多标签样本上教师误判导致的负迁移。
2. **临床可解释波形归因与节律分析**：
   - **1D Grad-CAM++** 对齐 `stage4` 时域特征生成 $[0, 1]$ 时间热力图，直观高亮引发异常判别的 QRS/ST-T 间期。
   - **Pan-Tompkins 风格 R 峰检测** 实时计算心率（BPM）、平均 RR 间期、SDNN 心率变异性及带内估计信噪比。
3. **精准信噪比校准的可穿戴生理噪声实验室**：
   - 支持呼吸基线漂移、高频肌电突发干扰、近奈奎斯特工频耦合（49.4–49.8 Hz 调幅 + 48.5 Hz 边带）与多源复合伪影的 $\pm 0.2\text{ dB}$ 校准注入与压力评测。
4. **交互式液态玻璃心电工作台**：
   - 包含 **实时监护舱**、**无边框跨导联流体光学蒸馏解剖室** 与 **同轴叠绘残差阴影噪声实验室**，支持自定义单导联 CSV/TXT 上传与 Markdown 筛查报告导出。

---

## 2. 实验主结果（PTB-XL Fold 10, 3 随机种子均值 ± 标准差）

| 模型 | 参数量 | CPU 单条耗时 | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE | STTC | CD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher-12L (上限)** | 2,967,685 | 11.17 ms | 0.9115 ± 0.0029 | 0.7812 ± 0.0018 | 0.7151 ± 0.0010 | 0.0330 ± 0.0091 | 0.9308 | 0.9239 |
| **Student-1L-Base** | 742,405 | 5.48 ms | 0.8347 ± 0.0017 | 0.6496 ± 0.0020 | 0.6130 ± 0.0065 | 0.0220 ± 0.0077 | 0.8775 | 0.8158 |
| **Student-1L-RespKD** | 742,405 | 5.48 ms | **0.8370 ± 0.0010** | **0.6513 ± 0.0030** | 0.6167 ± 0.0009 | 0.0453 ± 0.0101 | 0.8795 | **0.8235** |
| **Student-1L-FeatKD** | 742,405 | 5.48 ms | 0.8358 ± 0.0008 | 0.6498 ± 0.0030 | 0.6119 ± 0.0017 | **0.0267 ± 0.0045** | 0.8788 | 0.8222 |
| **CardioDistill-1L (本文)** | **742,405** | **5.48 ms** | 0.8357 ± **0.0005** | 0.6489 ± 0.0016 | **0.6172 ± 0.0028** | 0.0427 ± 0.0181 | **0.8803** | 0.8216 |

关键附加验证结果：
- **导联配置对比（Seed 42）**：单导联 `Lead-II-CardioDistill` 较基线由 0.8481 提升至 **0.8493**（MI 由 0.8202 升至 0.8240，Macro-F1 由 0.6261 升至 0.6380）；增加至 `I+II` 双导联后达到 **0.8852–0.8856**。
- **消融实验（Seed 42）**：移除置信度门控导致 Macro-AUROC 由 0.8360 下降至 0.8349、Macro-F1 由 0.6183 降至 0.6162。
- **诚实边界分析**：在全信噪比呼吸基线漂移和 20/15/10 dB 多源复合噪声下，`CardioDistill-1L` 稳定优于基线；但在 5 dB 极强高频肌电与近奈奎斯特工频混叠下存在轻微过拟合高频细节现象（0.8174 vs 0.8266），需结合带噪蒸馏增强进一步改进。

---

## 3. 快速上手（零数据集下载 3 步体验工作台）

仓库已预置标准模型权重（`checkpoints/*.pt`）、12 例匿名 Fold-10 测试病例（`demo_assets/cases.json`）及打包后的前端静态资源（`frontend/dist/`），克隆后无需下载数据集，也无需安装 Node.js 即可运行：

### 步骤 1：首次克隆安装 Python 依赖
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -e .

# 可选：若需运行单元测试与 API 集成测试
.venv\Scripts\pip.exe install -e .[dev]
```

### 步骤 2：Windows 一键启动
```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_app.ps1
```
脚本将自动拉起本地 FastAPI 真机推理服务并打开 `http://127.0.0.1:8000`（默认纯 CPU 运行，单条全流程含 Grad-CAM++ 耗时约 13.6 ms）。

### 步骤 3：手动命令启动（可选）
```powershell
# 1. 启动后端与内置生产前端
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

# 2. 若需前端热更新开发调试（需额外安装 Node.js）
npm --prefix frontend ci
npm --prefix frontend run dev
```

---

## 4. 完整实验与论文图表复现

如需从原始 PTB-XL 数据集从头下载、训练并生成全部 300 DPI 图表与 Word 论文：

```powershell
# 1. 下载并预处理 PTB-XL 100 Hz 数据集（验证零跨集患者重叠）
.venv\Scripts\python.exe scripts/download_ptbxl.py

# 2. 运行三随机种子主实验、消融实验、多导联对比与可穿戴噪声评测（支持断点续跑）
.venv\Scripts\python.exe scripts/run_experiments.py

# 3. 导出 12 例交互工作台病例资产并绘制 6 张 300 DPI 科研插图
.venv\Scripts\python.exe scripts/export_demo_assets.py --device cpu
.venv\Scripts\python.exe scripts/generate_figures.py

# 4. 生成学术排版 Word 文档 paper/course_paper.docx
.venv\Scripts\python.exe scripts/build_paper_docx.py

# 5. 运行全部 22 项核心算法与 API 集成测试
.venv\Scripts\pytest.exe tests/test_core.py tests/test_api.py
```

---

## 5. 目录结构

```text
├── backend/                     # FastAPI 实时真机推理后端（含 /api/cases, /api/analyze, /api/metrics）
├── checkpoints/                 # 预训练标准化模型权重（teacher_12l, baseline, cardiodistill）
├── demo_assets/                 # 12 例 Fold-10 匿名典型心电测试病例 (cases.json)
├── experiments/results/         # 完整实验统计 summary.json, main_results.csv 与逐模型记录
├── frontend/                    # React + TypeScript + Vite 液态玻璃交互前端（含预构建 dist/）
├── paper/                       # 中文课程研究论文 (course_paper.md / .docx) 与 7 张配图
├── scripts/                     # 数据下载、实验训练、图表绘制、Word 构建与一键启动脚本
├── src/cardiodistill/           # 核心算法包（数据预处理、骨干网络、置信门控蒸馏、Grad-CAM++、噪声）
├── tests/                       # 单元测试与 FastAPI 集成测试（22/22 通过）
└── LICENSE                      # MIT 开源协议
```

---

## 6. 开源协议

本项目基于 [MIT License](LICENSE) 开源发布。数据归属与引用请遵循 PhysioNet PTB-XL 官方协议。
