# CardioDistill

**基于置信度门控双层跨导联知识蒸馏的轻量单导联心电异常筛查、1D Grad-CAM++ 波形归因与液态玻璃交互工作台**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/qqp666/CardioDistill/actions/workflows/ci.yml/badge.svg)](https://github.com/qqp666/CardioDistill/actions/workflows/ci.yml)

[English](README.md) | [简体中文](README_zh.md)

### 38 秒项目演示视频

<!-- 将 exports/cardiodistill-demo-zh.mp4 拖入 GitHub 编辑器生成 user-attachments 链接后，把链接单独粘贴在下方即可自动渲染内嵌播放器 -->
> 🎬 带中文字幕的 38 秒实机演示视频已生成于 `exports/cardiodistill-demo-zh.mp4`，上传至 GitHub `user-attachments` 后可在此处直接播放。

---

## 项目简介与核心科研创新

> **教学科研演示与非临床诊断声明**：本项目为《医学人工智能导论》课程研究工程。系统全部输出均反映神经网络在公开心电队列上的统计拟合概率与时间注意度，**严禁用于任何真实临床诊断或医疗决策**。

智能手表、心电贴片等可穿戴设备通常仅采集单一肢体导联（Lead I），因缺少胸前及额面多视角空间投影，对心肌梗死（`MI`）、ST/T 改变（`STTC`）及传导障碍（`CD`）等空间相关性异常的检出能力明显弱于标准 12 导联临床心电图。**CardioDistill** 在不增加边缘推理成本的前提下，将 12 导联教师模型（`2.97M` 参数）学得的空间心电表征迁移至单导联轻量学生网络（`0.74M` 参数）：

1. **置信度门控双层跨导联知识蒸馏（`ConfidenceGatedDualKDLoss`）**：
   - 在离线训练阶段联合施加**温度缩放多标签 Sigmoid 响应蒸馏**（$\tau = 2.0$）与**训练期专用非线性 MLP 特征空间对齐**（L2 归一化余弦损失 + 均方误差）。
   - 根据教师预测概率与真实多标签的一致性构造**样本级置信度门控权重** $g_i \in [0.2, 1.0]$，动态抑制教师在难分样本上的错误软标签负迁移。
   - 推理部署时完全剥离教师模型与特征映射器：**参数量缩减 74.98%**（`2,967,685` → `742,405`），**纯 CPU 单条延迟仅 5.48 ms**（较教师加速 `2.04×`），**推理零附加开销**。
2. **多尺度通道注意力骨干网络（`MultiScaleSEResNet1D`）**：
   - 并行四分支多尺度茎层（$k \in \{3, 7, 15, 31\}$，在 100 Hz 下覆盖 30–310 ms 感受野）同步感知高频 QRS 主波与低频 P/ST-T 形态，经 4 级 SE-ResNet 残差块与 GAP + GMP 双池化输出 5 类诊断概率。
3. **1D Grad-CAM++ 时间归因与 Pan-Tompkins 节律监测**：
   - 针对末层特征 `stage4` 计算一维 Grad-CAM++ 时间关注热力图 $\in [0, 1]$，直接高亮 QRS 终末段、J 点及 ST-T 复极异常区间；同步提取心率（BPM）、平均 RR 间期、SDNN 变异性及带内信噪比。
4. **校准噪声实验室、浏览器离线 ONNX 模式与 Apple Watch CSV 导入**：
   - 支持呼吸基线漂移、肌电高频突发、近奈奎斯特 50 Hz 工频耦合及多源复合伪影的 $\pm 0.2\text{ dB}$ 校准注入与压力评测。
   - 新增基于 `onnxruntime-web` 的**纯浏览器本地离线推理**（单模型 `2.91 MB`，配合解析型 1D Grad-CAM++ 与 TypeScript Pan-Tompkins 算法），静态部署 `frontend/dist/` 即可运行，无需安装 Python，数据全程不离开用户设备。
   - 支持拖拽导入 **Apple Watch / 健康 App 心电 CSV**（自动识别中英文元数据头、`512 Hz` 采样率与欧美逗号小数）、12 导联 CSV、双列时序 CSV、TXT 及 JSON，并提供 10 秒滑动窗口预览与 30 秒内置示例文件（`frontend/public/sample_apple_watch_ecg.csv`）。
   - 同时内置 PyTorch 与 ONNX 权重（`checkpoints/`）、12 例匿名 Fold-10 病例（`demo_assets/cases.json`）及命令行推理工具 `cardiodistill predict`。

---

## CardioDistill 液态玻璃工作台实机展示

<p align="center">
  <img src="docs/assets/workbench-demo.gif" alt="CardioDistill 液态玻璃交互式心电辅助筛查工作台实机动态演示" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-monitor.png" alt="实时心电监护舱" width="100%"/>
      <br/><sub><b>实时监护舱</b>：Lead I 波形配合 60fps 荧光扫频光标、1D Grad-CAM++ 异常区间热力光柱及心率/SDNN/CPU 延迟遥测。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-12lead.png" alt="12 导联临床全景视图" width="100%"/>
      <br/><sub><b>12 导联临床全景</b>：支持在单导联 Lead I 与完整 12 导联同步全景之间一键切换，对照不同解剖方向波形表现。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-distill.png" alt="跨导联流体光学蒸馏解剖室" width="100%"/>
      <br/><sub><b>跨导联蒸馏解剖室</b>：12 导联空间注意力贝塞尔光束汇聚至 0.74M 悬浮门控节点，实时交互切换 Grad-CAM++ 焦点与五维雷达图。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-noiselab.png" alt="可穿戴噪声压力实验室" width="100%"/>
      <br/><sub><b>可穿戴噪声压力实验室</b>：10 dB 肌电干扰下的同轴叠绘与斜纹残差阴影示波器，底部光环实时对比基线与蒸馏概率保持率。</sub>
    </td>
  </tr>
</table>

---

## 系统架构

```mermaid
flowchart TB
    subgraph Input["1. 严格患者互斥 PTB-XL 输入（零重叠）"]
        I1["12 导联临床心电 (12 × 1000 @ 100 Hz)"]
        I2["单导联可穿戴心电 (Lead I, 1 × 1000)"]
    end

    subgraph Teacher["2. 冻结 12 导联教师模型 (2.97M 参数)"]
        T1["MultiScaleStem1D 多尺度茎层 (k = 3, 7, 15, 31)"]
        T2["4 级 SE-ResNet1D + GAP/GMP 双池化"]
        T3["教师 Logits z_T 与 1024 维表征 h_T"]
        T1 --> T2 --> T3
    end

    subgraph Distillation["3. 置信度门控双层蒸馏（仅训练期启用）"]
        D1["样本级一致性门控 g_i = clip(1 - |σ(z_T) - y|, 0.2, 1.0)"]
        D2["响应蒸馏：g_i · τ² · BCE(z_S/τ, σ(z_T/τ))"]
        D3["特征映射对齐：g_i · (余弦 + MSE)(ψ(h_S), h_T)"]
        D1 --> D2
        D1 --> D3
    end

    subgraph Student["4. 轻量学生模型 (0.74M 参数) 与交互工作台"]
        S1["学生 MultiScaleSEResNet1D (C=32, CPU 5.48 ms)"]
        S2["五类异常概率输出 (NORM, MI, STTC, CD, HYP)"]
        S3["1D Grad-CAM++ 热力归因 + Pan-Tompkins 节律指标"]
        S4["FastAPI 后端 / 浏览器离线 ONNX + Apple Liquid Glass 工作台"]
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

## 实验基准评测（RTX 4060 GPU · PTB-XL v1.0.3）

全部实验均基于 **PTB-XL v1.0.3 (100 Hz)** 严格按患者互斥划分执行：训练集 `17,084` 条（`14,823` 例患者）、验证集 Fold 9 `2,146` 条（`1,917` 例患者）、测试集 Fold 10 `2,158` 条（`1,877` 例患者），程序校验**跨集合患者重叠严格为 0**。

### 实验 1：三随机种子主模型对比（Seeds 42, 1024, 2025）

| 模型配置 | 参数量 | CPU 耗时 | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE ↓ | STTC | CD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher-12L（上限）** | 2,967,685 | 11.17 ms | 0.9115 ± 0.0029 | 0.7812 ± 0.0018 | 0.7151 ± 0.0010 | 0.0330 ± 0.0091 | 0.9308 | 0.9239 |
| Student-1L-Base（基线） | 742,405 | 5.48 ms | 0.8347 ± 0.0017 | 0.6496 ± 0.0020 | 0.6130 ± 0.0065 | **0.0220 ± 0.0077** | 0.8775 | 0.8158 |
| Student-1L-RespKD | 742,405 | 5.48 ms | **0.8370 ± 0.0010** | **0.6513 ± 0.0030** | 0.6167 ± 0.0009 | 0.0453 ± 0.0101 | 0.8795 | **0.8235** |
| Student-1L-FeatKD | 742,405 | 5.48 ms | 0.8358 ± 0.0008 | 0.6498 ± 0.0030 | 0.6119 ± 0.0017 | 0.0267 ± 0.0045 | 0.8788 | 0.8222 |
| **CardioDistill-1L（本文）** | **742,405** | **5.48 ms** | 0.8357 ± **0.0005** | 0.6489 ± 0.0016 | **0.6172 ± 0.0028** | 0.0427 ± 0.0181 | **0.8803** | 0.8216 |

*核心结论：三种跨导联蒸馏方案在 Macro-AUROC 上均稳定超越无蒸馏单导联基线；`CardioDistill-1L` 取得单导联最高 Macro-F1（`0.6172`）、最低三随机种子 AUROC 方差（`±0.0005`，较基线下降 70.6%）及最优 `STTC` 判别性能（`0.8803`），推理耗时仅为教师模型的 49%。*

<p align="center">
  <img src="paper/figures/fig2_main_comparison.png" alt="五类心电异常与宏平均 AUROC 三随机种子柱状对比" width="49%"/>
  <img src="paper/figures/fig3_roc_curves.png" alt="PTB-XL Fold 10 测试集 ROC 曲线对比" width="49%"/>
</p>

### 实验 2：组件消融、温度超参及导联配置对比（Seed 42, Fold 10）

| 实验分组 | 输入导联 | 置信门控 | 温度 $\tau$ | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE ↓ | MI | STTC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1L-Base 基线 | Lead I | — | — | 0.8340 | 0.6505 | 0.6110 | **0.0152** | 0.7912 | 0.8772 |
| RespKD（仅响应） | Lead I | 是 | 2.0 | **0.8380** | 0.6512 | 0.6178 | 0.0450 | **0.7921** | 0.8793 |
| FeatKD（仅特征） | Lead I | 是 | 2.0 | 0.8359 | **0.6526** | 0.6106 | 0.0281 | 0.7879 | 0.8804 |
| NoGate（移除门控） | Lead I | **否** | 2.0 | 0.8349 | 0.6493 | 0.6162 | 0.0480 | 0.7873 | **0.8811** |
| Temp-1.0 消融 | Lead I | 是 | 1.0 | 0.8360 | 0.6520 | 0.6072 | 0.0315 | 0.7882 | 0.8777 |
| Temp-4.0 消融 | Lead I | 是 | 4.0 | 0.8363 | 0.6511 | 0.6130 | 0.0649 | 0.7887 | 0.8800 |
| **CardioDistill 完整** | Lead I | 是 | 2.0 | 0.8360 | 0.6488 | **0.6183** | 0.0512 | 0.7877 | 0.8805 |
| Lead-II-Base | Lead II | — | — | 0.8481 | 0.6659 | 0.6261 | 0.0345 | 0.8202 | 0.8800 |
| **Lead-II-CardioDistill** | **Lead II** | 是 | 2.0 | **0.8493** | **0.6682** | **0.6380** | 0.0460 | **0.8240** | **0.8828** |
| 2-Lead-Base | I + II | — | — | **0.8856** | **0.7363** | 0.6719 | 0.0311 | 0.8679 | **0.9181** |
| 2-Lead-CardioDistill | I + II | 是 | 2.0 | 0.8852 | 0.7354 | **0.6746** | 0.0442 | **0.8725** | 0.9138 |

*核心结论：移除置信度门控（`NoGate`）导致 Macro-AUROC 由 `0.8360` 降至 `0.8349`、Macro-F1 由 `0.6183` 降至 `0.6162`；在单导联 Lead II 上蒸馏模型全面超越基线（AUROC `0.8493`、F1 `0.6380`）；增补第二路正交导联（`I + II`）后可弥补至 12 导联教师上限之间约 63.5% 的性能鸿沟。*

### 实验 3：四类校准可穿戴生理噪声压力鲁棒性（三随机种子 Macro-AUROC）

| 噪声类型 | 模型 | Clean | 20 dB | 15 dB | 10 dB | 5 dB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 呼吸基线漂移 | Student-1L-Base | 0.8347 | 0.8350 | 0.8352 | 0.8349 | 0.8331 |
| 呼吸基线漂移 | **CardioDistill-1L** | **0.8357** | **0.8361** | **0.8362** | **0.8360** | **0.8347** |
| 肌电突发伪影 | Student-1L-Base | 0.8347 | 0.8349 | 0.8346 | **0.8329** | **0.8272** |
| 肌电突发伪影 | CardioDistill-1L | **0.8357** | **0.8358** | **0.8351** | 0.8324 | 0.8249 |
| 50 Hz 工频耦合 | Student-1L-Base | 0.8347 | 0.8347 | **0.8345** | **0.8332** | **0.8266** |
| 50 Hz 工频耦合 | CardioDistill-1L | **0.8357** | **0.8355** | 0.8341 | 0.8280 | 0.8174 |
| 多源复合干扰 | Student-1L-Base | 0.8347 | 0.8348 | 0.8347 | 0.8340 | **0.8303** |
| 多源复合干扰 | **CardioDistill-1L** | **0.8357** | **0.8362** | **0.8364** | **0.8352** | 0.8291 |

*诚实边界说明：在全信噪比呼吸基线漂移及 20/15/10 dB 多源复合干扰下，`CardioDistill-1L` 稳定优于基线；但在 `5 dB` 极强近奈奎斯特工频混叠下存在轻微高频敏感现象（`0.8174` vs. `0.8266`），表明干净信号蒸馏需结合带噪一致性训练或硬件陷波滤波。*

<p align="center">
  <img src="paper/figures/fig4_ablation_leads.png" alt="消融与多导联配置对比" width="32%"/>
  <img src="paper/figures/fig5_noise_robustness.png" alt="四类噪声退化曲线" width="32%"/>
  <img src="paper/figures/fig6_waveform_attribution.png" alt="1D Grad-CAM++ 波形归因" width="32%"/>
</p>

---

## 安装与快速上手

### 方式一：纯浏览器离线 ONNX 模式（免装 Python，静态托管可用）

`frontend/dist/` 已打包好自包含 ONNX 模型（`student_1l_cardiodistill.onnx` 与 `student_1l_baseline.onnx`）、精简 WASM 运行时（在 30 秒 512 Hz Apple Watch 示例心电 CSV 上实测浏览器离线推理延迟 `17.2 ms`）与匿名演示病例。任意静态服务器托管 `frontend/dist/`（或运行 `cd frontend && npx vite preview --host 127.0.0.1 --port 4173`）即可直接在浏览器打开，点击 **导入波形** 或将 Apple Watch 导出的心电 CSV 拖入页面，全程本地解析与离线推理。

### 方式二：完整 Python 工作台与命令行工具

需要 Python 3.10+。仓库已内置预训练权重、12 例匿名测试病例及前端静态打包资源，**克隆后无需下载 PTB-XL 数据集，也无需安装 Node.js** 即可直接运行（`onnxruntime` 已包含在 `.[dev]` 中；仅需重新运行 `scripts/export_onnx.py` 导出模型时再安装 `onnx`）：

```powershell
git clone https://github.com/qqp666/CardioDistill.git
cd CardioDistill
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"
```

### 一键启动液态玻璃交互工作台（支持 PyTorch / 离线 ONNX 双引擎切换）

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_app.ps1
```

启动后自动打开 `http://127.0.0.1:8000`（纯 CPU 推理，单条含 Grad-CAM++ 全流程仅约 13.6 ms）。如需手动启动：

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### 命令行单文件快速筛查

```bash
cardiodistill predict frontend/public/sample_apple_watch_ecg.csv --start-sec 5
```

### 从零复现实验、ONNX 导出、图表与课程论文

```powershell
python scripts/download_ptbxl.py
python scripts/run_experiments.py
python scripts/export_demo_assets.py --device cpu
python scripts/export_onnx.py
python scripts/generate_figures.py
python scripts/build_paper_docx.py
```

### 测试验证

```bash
pytest tests/test_core.py tests/test_api.py tests/test_onnx_and_io.py -q
```

---

## 开源协议与引用

本项目基于 [MIT License](LICENSE) 开源发布，数据归属与引用请遵循 PhysioNet PTB-XL 官方协议。学术引用元数据见 [CITATION.cff](CITATION.cff)。
