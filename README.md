<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="CardioDistill Animated Hero Banner" width="100%"/>
</p>

<p align="center">
  <a href="README.md"><b>🇨🇳 简体中文主页</b></a> &nbsp;|&nbsp;
  <a href="README_en.md"><b>🇺🇸 English Documentation</b></a> &nbsp;|&nbsp;
  <a href="paper/102400225_邱青鹏_医学人工智能导论.docx"><b>📄 课程论文 (Word)</b></a> &nbsp;|&nbsp;
  <a href="docs/assets/cardiodistill-explainer-zh.mp4"><b>🎬 讲解视频 (02:22)</b></a>
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.6%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX%20Runtime-WebAssembly-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX Runtime Web"/></a>
  <a href="https://github.com/qqp666/CardioDistill/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/Pytest-25%2F25%20Passed-28A745?style=for-the-badge&logo=githubactions&logoColor=white" alt="Tests 25/25"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge" alt="MIT License"/></a>
</p>

<p align="center">
  <a href="#video-walkthrough">🎬 视频讲解</a> &nbsp;·&nbsp;
  <a href="#-核心科研问题与四大创新">💡 核心创新</a> &nbsp;·&nbsp;
  <a href="#-apple-liquid-glass-交互工作台实机动态图解">🖥️ 动态工作台</a> &nbsp;·&nbsp;
  <a href="#-系统架构与数学原理">📐 架构原理</a> &nbsp;·&nbsp;
  <a href="#-ptb-xl-零患者泄漏三随机种子实测基准">📊 实验基准</a> &nbsp;·&nbsp;
  <a href="#-给评阅老师的仓库结构导览地图">🗂️ 评阅导览</a> &nbsp;·&nbsp;
  <a href="#-三种零门槛体验方式与-cli-实测">🚀 快速体验</a>
</p>

---

> [!IMPORTANT]
> **课程研究与非临床诊断声明**：CardioDistill 为《医学人工智能导论》课程论文[《基于置信度门控跨导联蒸馏的单导联心电筛查与离线归因》](paper/102400225_邱青鹏_医学人工智能导论.docx)配套的开源科研与工程作品。工作台与命令行输出均反映深度神经网络在公开 PTB-XL 队列上学习的统计特征与时间注意力分数，**仅用于教学科研演示，严禁用于任何真实临床诊断或医疗决策**。

## ⚡ 30 秒看懂 CardioDistill

面向**智能手表等可穿戴单导联心电（Lead I）**面临的空间视野受限、可解释性不足与隐私上传顾虑，**CardioDistill** 将 **12 导联临床教师模型（2.97M 参数）** 通过**样本级置信度门控双层知识蒸馏**压缩进 **0.74M 参数单导联学生网络**，并进一步导出为 **`2,914.4 KB`（约 `2.85 MB`）自包含 ONNX 模型**，实现**无需安装 Python 的纯浏览器本地离线筛查**与 **Apple Watch 心电 CSV 拖拽解析**。

| 关键维度 | 核心量化指标 | 工程与学术意义 |
| :--- | :--- | :--- |
| **模型轻量化** | **`2,967,685` → `742,405` 参数（`-74.98%`）** | 蒸馏后完全剥离 12 导联教师与特征投影头，边缘零附加计算 |
| **端侧推理速度** | **CPU `5.48 ms`（`2.04×` 加速） · 浏览器 WASM `17.2–20.9 ms`** | 满足穿戴端毫秒级响应与纯前端隐私离线分析 |
| **跨导联蒸馏增益** | **Macro-F1 `0.6172`（1L 最高） · 三种子方差 `↓70.6%`** | `CardioDistill-1L` 稳居单导联最高 F1，同时大幅收敛随机波动 |
| **可解释性精度** | **解析型 1D Grad-CAM++ 实测最大误差 `3.53e-5`（`< 5e-4`）** | 浏览器端无需自动求导即可精准复现 PyTorch QRS / ST-T 热力归因 |
| **真实世界适配** | **支持 Apple Watch 512 Hz CSV + 10s 滑窗** | 自动解析中英文健康导出头、欧美逗号小数与多导联时间序列 |
| **工程与论文完备度** | **25 项 Pytest 全通 + CI + 300 DPI 图表 + Word 论文** | 克隆仓库无需下载 PTB-XL 数据集、无需安装 Node.js 即可运行 |

---

<a id="video-walkthrough"></a>
## 🎬 配音讲解剪辑视频（02:22 全流程导览 · 逐词实时字幕）

https://github.com/user-attachments/assets/8d766f89-70e3-4c15-a6ec-b871ecaef08a

<p align="center">
  <sub><b>🎬 1280×720 · 24fps · 02:22 · 中文神经网络配音 + 逐词实时高亮字幕 + 背景音效 · 仓库备份：<a href="docs/assets/cardiodistill-explainer-zh.mp4"><code>docs/assets/cardiodistill-explainer-zh.mp4</code></a> · <a href="docs/assets/cardiodistill-explainer-zh.srt"><code>SRT 字幕</code></a></b></sub>
</p>

### 视频 8 章节剪辑时间轴

| 章节 | 时间区间 | 时长 | 核心画面与讲解内容 |
| :--- | :---: | :---: | :--- |
| **01 开场痛点** | `00:00 - 00:19` | `19.6s` | 动态心电扫频冷开场 + 指标动画弹出，阐明穿戴单导联空间信息缺口 |
| **02 门控双层蒸馏** | `00:19 - 00:36` | `16.5s` | 架构图 Ken Burns 推镜展示冻结 12 导联教师、样本一致性门控 $g_i$ 与特征投影对齐 |
| **03 实时监护归因** | `00:36 - 00:51` | `15.7s` | 实机演示 60fps 扫频示波、双色 1D Grad-CAM++ 热力柱、BPM/SDNN 及 12 导联切换 |
| **04 蒸馏解剖室** | `00:51 - 01:09` | `17.8s` | 12 导联贝塞尔光纤流拓扑、心梗置信度跃升 `+30.9%`（`63.5% → 94.4%`）与交互热点切换 |
| **05 噪声压力测试** | `01:09 - 01:26` | `17.3s` | `±0.2 dB` 校准基线/肌电/工频/复合伪影切换，同轴斜纹残差对比与坦诚边界分析 |
| **06 离线手表导入** | `01:26 - 01:45` | `18.9s` | 一键切入纯浏览器**离线 ONNX** 模式，加载 30s `512 Hz` Apple Watch CSV 并滑动 10s 窗口 |
| **07 基准与消融** | `01:45 - 02:03` | `17.7s` | PTB-XL v1.0.3 三随机种子主实验、消融（`NoGate`/`Lead II`/`I+II`）与噪声退化曲线 |
| **08 开源复现** | `02:03 - 02:22` | `18.9s` | 终端实测 `cardiodistill predict` CLI 输出、`25/25 Pytest` 通过徽章与非临床声明 |

---

## 💡 核心科研问题与四大创新

| 现实工程与科研痛点 | CardioDistill 的解决设计 | 实测验证结果 |
| :--- | :--- | :--- |
| **1. 单导联空间缺失**：手表仅含 Lead I，对心梗 `MI` 与传导阻滞 `CD` 表现受限 | **置信度门控双层蒸馏（`ConfidenceGatedDualKDLoss`）**：训练期联合迁移 12 导联响应分布与非线性隐层表征 | Lead I `Macro-F1` 达 **`0.6172`**，三随机种子方差降低 **`70.6%`**，训练后零推理负担 |
| **2. 难分样本负迁移**：多标签心电存在教师模型误判或模糊病例，硬对齐易拉偏学生 | **样本级教师一致性门控 $g_i \in [0.2, 1.0]$**：按教师与真值一致性动态降权模糊样本 | 单随机种子下移除门控（`NoGate`）后 `AUROC 0.8360 → 0.8349`、`F1 0.6183 → 0.6162`（`ECE 0.0480` vs `0.0512`、`STTC 0.8811` vs `0.8805`），呈小幅正向趋势，仍有待多种子复核 |
| **3. 黑盒预测不可信**：医疗 AI 若只输出单数字，医生与师生无法核查模型依据 | **解析型 1D Grad-CAM++ + Pan-Tompkins 节律监测**：在浏览器 WASM 零求导环境下闭式精准计算热力图 | 与 PyTorch 原生 `GradCAM1DPlusPlus` 全五类最大绝对误差 **`3.53e-5`（`< 5e-4`）**，同步输出 BPM/SDNN |
| **4. 隐私顾虑与环境门槛**：传统模型需配 Python 后端且上传个人心电存在隐私风险 | **浏览器 WebAssembly ONNX + 智能 CSV 导入器**：`2.85 MB`（`2,914.4 KB`）模型在前端本地直接推理 | 断网/纯静态托管下 **`17.2–20.9 ms`** 完成分析，支持 Apple Watch `512 Hz` 与欧美逗号小数 |

---

## 🖥️ Apple Liquid Glass 交互工作台实机动态图解

为避免传统医疗软件死板割裂的表格界面，工作台围绕 **Apple Health + Apple Liquid Glass 液态玻璃 3D 质感**设计，所有画面均由后端 PyTorch 或前端 ONNX WASM **实时真机推理驱动**。

### 1. 全工作区实机穿梭总览（实时监护 → 12 导联 → 蒸馏解剖 → 噪声实验室 → 离线手表推理）

<p align="center">
  <img src="docs/assets/workbench-demo.gif" alt="CardioDistill 液态玻璃全工作区实时交互动图" width="100%"/>
</p>

### 2. 四大核心界面实机高清截图

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-monitor.png" alt="实时心电监护舱" width="100%"/>
      <br/><sub><b>① 实时心电监护舱</b>：60fps 荧光扫频光标配合双色（洋红 + 暖琥珀）1D Grad-CAM++ 热力柱、心跳声学波纹环与 Pan-Tompkins BPM/SDNN 遥测。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-12lead.png" alt="12 导联临床全景" width="100%"/>
      <br/><sub><b>② 12 导联临床全景</b>：支持在单导联 Lead I 与同步 12 导联（I–V6）之间一键折射切换，辅助教学对照空间解剖差异。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-distill.png" alt="跨导联流体光学蒸馏解剖室" width="100%"/>
      <br/><sub><b>③ 跨导联光学蒸馏解剖室</b>：12 路导联按注意力发射粗细各异的贝塞尔光束汇聚到 0.74M 门控节点；点击右侧类别条可即时重算热力焦点。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-noiselab.png" alt="可穿戴噪声压力实验室" width="100%"/>
      <br/><sub><b>④ 可穿戴噪声压力实验室</b>：10 dB 肌电突发干扰下的同轴叠绘 + 斜纹残差阴影示波器，底部流光圆环实时定量基线与蒸馏模型保持率。</sub>
    </td>
  </tr>
</table>

### 3. 实用工具亮点动态演示：Apple Watch 离线导入与校准噪声压力测试

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/apple-watch-import.gif" alt="Apple Watch 心电 CSV 导入与纯浏览器离线 ONNX 推理动图" width="100%"/>
      <br/><sub><b>纯浏览器离线导入与 10 秒滑窗（无需 Python）</b>：自动识别 <code>512 Hz</code> Apple Watch 元数据头与 <code>µV</code> 单位，拖动 10 秒红框预览窗口后在本地 WASM <b>17.2 ms</b> 出结果。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/noise-stress-demo.gif" alt="四种校准可穿戴噪声压力测试动态切换" width="100%"/>
      <br/><sub><b>±0.2 dB 校准噪声压力切换</b>：无缝切换呼吸基线漂移（15 dB）、肌电高频突发（10 dB）与多源复合干扰，实时对比纯净参考轨迹与畸变残差面积。</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-import.png" alt="Apple Watch CSV 导入弹窗实机截图" width="100%"/>
      <br/><sub><b>智能导入弹窗</b>：显示 <code>15,360 点 · 30.0s · 512 Hz</code> 解析标签及全局波形窗口框。</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/workbench-offline-aw.png" alt="浏览器离线 ONNX 模式下 Apple Watch 波形分析结果" width="100%"/>
      <br/><sub><b>浏览器离线 ONNX 实测画面</b>：右上角绿灯标示离线模式，心率 <code>66 BPM</code>、<code>MI 97.9%</code> 全程数据不离本机。</sub>
    </td>
  </tr>
</table>

---

## 📐 系统架构与数学原理

<p align="center">
  <img src="paper/figures/fig1_architecture.png" alt="CardioDistill 置信度门控双层跨导联知识蒸馏架构图" width="96%"/>
</p>

```mermaid
flowchart TB
    subgraph Input["1. 严格患者互斥 PTB-XL / Apple Watch 输入"]
        I1["12 导联临床心电 (12 × 1000 @ 100 Hz)"]
        I2["单导联穿戴心电 / 手表 512 Hz 滑窗重采样 (1 × 1000)"]
    end

    subgraph Teacher["2. 冻结 12 导联教师模型 (2.97M 参数)"]
        T1["MultiScaleStem1D 并行四尺度茎层 (k = 3, 7, 15, 31)"]
        T2["4 级 SE-ResNet1D + GAP/GMP 双池化"]
        T3["教师 Logits z_T 与 1024 维高层表征 h_T"]
        T1 --> T2 --> T3
    end

    subgraph Distillation["3. 样本级置信度门控双层蒸馏（仅训练阶段启用）"]
        D1["一致性门控 g_i = clip(1 - |σ(z_T) - y|, 0.2, 1.0)"]
        D2["响应蒸馏：g_i · τ² · BCE(z_S/τ, σ(z_T/τ))"]
        D3["特征映射对齐：g_i · (Cosine + MSE)(ψ(h_S), h_T)"]
        D1 --> D2
        D1 --> D3
    end

    subgraph Student["4. 边缘学生模型 (0.74M) · 双端推理工作台"]
        S1["学生 MultiScaleSEResNet1D (C=32 · 5.48 ms CPU · 2.85 MB ONNX)"]
        S2["五类诊断概率 (NORM, MI, STTC, CD, HYP)"]
        S3["解析型 1D Grad-CAM++ 归因 + Pan-Tompkins BPM/SDNN"]
        S4["FastAPI PyTorch 后端 / 浏览器本地 ONNX WASM 离线引擎"]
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

<details>
<summary><b>🔬 点击展开：核心数学推导、闭式 1D Grad-CAM++ 定理与信号重采样细节</b></summary>

1. **样本级置信度门控双层蒸馏目标函数 (`src/cardiodistill/training/distillation.py`)**：
   设 12 导联教师输出 logits 为 $z_T \in \mathbb{R}^K$，真实多标签为 $y \in \{0, 1\}^K$（$K=5$），每个样本的教师真值一致性门控定义为：
   $$g_i = \operatorname{clip}\left(1 - \frac{1}{K}\sum_{k=1}^{K} \left|\sigma(z_{T,i,k}) - y_{i,k}\right|,\; 0.2,\; 1.0\right)$$
   总蒸馏损失融合标签二元交叉熵、温度缩放响应蒸馏（$\tau = 2.0$）与训练期专用非线性 MLP 投影特征对齐（L2 归一化余弦损失 + MSE）：
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(z_S, y) + \alpha \cdot g_i \tau^2 \mathcal{L}_{\text{BCE}}\left(\frac{z_S}{\tau}, \sigma\left(\frac{z_T}{\tau}\right)\right) + \beta \cdot g_i \left[1 - \cos(\psi(h_S), h_T) + \frac{1}{2}\|\widehat{\psi(h_S)} - \widehat{h_T}\|_2^2\right]$$

2. **浏览器零求导闭式 1D Grad-CAM++ (`frontend/src/engine/onnxInference.ts` · `src/cardiodistill/explain/gradcam1d.py`)**：
   对于末层特征图 $A \in \mathbb{R}^{C \times T}$（$C=256, T=125$）经 GAP + GMP 拼接再过线性层 $W \in \mathbb{R}^{5 \times 2C}$ 的网络结构，第 $c$ 类 logit 对特征图任意位置的偏导存在精确解析闭式解：
   $$\frac{\partial z_c}{\partial A_{k,t}} = \frac{W_{c,k}}{T} + W_{c, C+k}\cdot \mathbb{I}\left[t = \arg\max_{\tau} A_{k,\tau}\right]$$
   据此直接套用 Grad-CAM++ 二阶/三阶梯度归一化加权，再通过与 PyTorch `F.interpolate(..., mode="linear", align_corners=False)` 完全对齐的线性插值映射回 $L=1000$ 采样点，在浏览器 WebAssembly 中无需任何反向传播即可得到与 PyTorch 实测最大误差 `3.53e-5`（远低于 `< 5e-4` 验收阈值）的时域归因曲线。

3. **抗混叠降采样与可穿戴噪声校准**：
   - 导入高于 110 Hz 的穿戴记录（如 Apple Watch 512 Hz）时，先按降采样比 $k = \lfloor f_s / 100 \rceil$ 做边界保真均值滤波抗混叠，再线性插值到 `1000` 点（10 秒 @ 100 Hz）。
   - 四类可穿戴伪影（呼吸基线漂移 `0.15-0.38 Hz`、肌电高斯突发型带通 `20-45 Hz`、近奈奎斯特 `49.4-49.8 Hz + 48.5 Hz` 工频调制耦合及加权复合伪影）均按逐通道精确功率标定到目标信噪比 `±0.2 dB`。

</details>

---

## 📊 PTB-XL 零患者泄漏三随机种子实测基准

所有模型在 **PTB-XL v1.0.3 (100 Hz)** 上完成训练与评测，并通过 `verify_patient_splits` 程序化校验跨折患者零重叠：训练集 `17,084` 条（`14,823` 患者，Fold 1–8）、验证集 `2,146` 条（`1,917` 患者，Fold 9）、测试集 `2,158` 条（`1,877` 患者，Fold 10），**`patient_overlap = 0`**。

### 实验 1：三随机种子主基准对比（Seeds 42, 1024, 2025 · Fold-10 测试集）

| 模型方案 | 参数量 | CPU 单条耗时 | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE ↓ | STTC AUROC | CD AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher-12L (上限教师)** | 2,967,685 | 11.17 ms | 0.9115 ± 0.0029 | 0.7812 ± 0.0018 | 0.7151 ± 0.0010 | 0.0330 ± 0.0091 | 0.9308 | 0.9239 |
| Student-1L-Base (无蒸馏基线) | 742,405 | 5.48 ms | 0.8347 ± 0.0017 | 0.6496 ± 0.0020 | 0.6130 ± 0.0065 | **0.0220 ± 0.0077** | 0.8775 | 0.8158 |
| Student-1L-RespKD (响应蒸馏) | 742,405 | 5.48 ms | **0.8370 ± 0.0010** | **0.6513 ± 0.0030** | 0.6167 ± 0.0009 | 0.0453 ± 0.0101 | 0.8795 | **0.8235** |
| Student-1L-FeatKD (特征蒸馏) | 742,405 | 5.48 ms | 0.8358 ± 0.0008 | 0.6498 ± 0.0030 | 0.6119 ± 0.0017 | 0.0267 ± 0.0045 | 0.8788 | 0.8222 |
| **CardioDistill-1L (本方案)** | **742,405** | **5.48 ms** | 0.8357 ± **0.0005** | 0.6489 ± 0.0016 | **0.6172 ± 0.0028** | 0.0427 ± 0.0181 | **0.8803** | 0.8216 |

> 注：三个随机种子仅用于粗略估计标准差，`0.001` 量级的 AUROC 差异不宜过度解读；软标签响应蒸馏在提升排序与阈值稳定性的同时会抬升校准误差（ECE `0.0220 → 0.0427`）。

<p align="center">
  <img src="paper/figures/fig2_main_comparison.png" alt="三随机种子五类异常主实验对比" width="49%"/>
  <img src="paper/figures/fig3_roc_curves.png" alt="Fold-10 测试集 ROC 曲线对比" width="49%"/>
</p>

### 实验 2：门控机制消融、蒸馏温度与多导联配置评测（Seed 42 · Fold-10）

| 实验变体 | 输入导联 | 置信度门控 | 温度 $\tau$ | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE ↓ | MI AUROC | STTC AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1L-Base | Lead I | — | — | 0.8340 | 0.6505 | 0.6110 | **0.0152** | 0.7912 | 0.8772 |
| RespKD | Lead I | 是 | 2.0 | **0.8380** | 0.6512 | 0.6178 | 0.0450 | **0.7921** | 0.8793 |
| FeatKD | Lead I | 是 | 2.0 | 0.8359 | **0.6526** | 0.6106 | 0.0281 | 0.7879 | 0.8804 |
| NoGate (消融去掉门控) | Lead I | **否** | 2.0 | 0.8349 | 0.6493 | 0.6162 | 0.0480 | 0.7873 | **0.8811** |
| Temp-1.0 | Lead I | 是 | 1.0 | 0.8360 | 0.6520 | 0.6072 | 0.0315 | 0.7882 | 0.8777 |
| Temp-4.0 | Lead I | 是 | 4.0 | 0.8363 | 0.6511 | 0.6130 | 0.0649 | 0.7887 | 0.8800 |
| **CardioDistill-1L** | Lead I | 是 | 2.0 | 0.8360 | 0.6488 | **0.6183** | 0.0512 | 0.7877 | 0.8805 |
| Lead-II-Base | Lead II | — | — | 0.8481 | 0.6659 | 0.6261 | 0.0345 | 0.8202 | 0.8800 |
| **Lead-II-CardioDistill** | **Lead II** | 是 | 2.0 | **0.8493** | **0.6682** | **0.6380** | 0.0460 | **0.8240** | **0.8828** |
| 2-Lead-Base | I + II | — | — | **0.8856** | **0.7363** | 0.6719 | 0.0311 | 0.8679 | **0.9181** |
| 2-Lead-CardioDistill | I + II | 是 | 2.0 | 0.8852 | 0.7354 | **0.6746** | 0.0442 | **0.8725** | 0.9138 |

> 注：单种子下 `NoGate` 消融差异与三随机种子方差处于同一量级，仅表明门控对判别指标呈小幅正向趋势；将单电极转为 `Lead II` 后可整体提升 AUROC / F1 / MI / STTC（`CD` 持平，`0.8701` vs `0.8707`），而扩展至 `I + II` 双导联可弥补单导联基线（`0.8340`）与同种子 12 导联教师（`0.9148`）间约 `63%–64%` 的差距。

### 实验 3：校准可穿戴噪声压力测试（三随机种子 Macro-AUROC 均值 ± 标准差） & ONNX 一致性校验

| 噪声类型 | 对比模型 | Clean | 20 dB | 15 dB | 10 dB | 5 dB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 呼吸基线漂移 (`baseline_wander`) | Student-1L-Base | 0.8347 ± 0.0017 | 0.8350 ± 0.0015 | 0.8352 ± 0.0016 | 0.8349 ± 0.0017 | 0.8331 ± 0.0015 |
| 呼吸基线漂移 (`baseline_wander`) | **CardioDistill-1L** | **0.8357 ± 0.0005** | **0.8361 ± 0.0005** | **0.8362 ± 0.0006** | **0.8360 ± 0.0009** | **0.8347 ± 0.0013** |
| 肌电突发伪影 (`emg`) | Student-1L-Base | 0.8347 ± 0.0017 | 0.8349 ± 0.0016 | 0.8346 ± 0.0013 | **0.8329 ± 0.0010** | **0.8272 ± 0.0010** |
| 肌电突发伪影 (`emg`) | CardioDistill-1L | **0.8357 ± 0.0005** | **0.8358 ± 0.0006** | **0.8351 ± 0.0017** | 0.8324 ± 0.0033 | 0.8249 ± 0.0056 |
| 50 Hz 近奈奎斯特耦合 (`powerline_50hz`) | Student-1L-Base | 0.8347 ± 0.0017 | 0.8347 ± 0.0016 | **0.8345 ± 0.0014** | **0.8332 ± 0.0015** | **0.8266 ± 0.0031** |
| 50 Hz 近奈奎斯特耦合 (`powerline_50hz`) | CardioDistill-1L | **0.8357 ± 0.0005** | **0.8355 ± 0.0010** | 0.8341 ± 0.0037 | 0.8280 ± 0.0115 | 0.8174 ± 0.0172 |
| 多源复合干扰 (`combined`) | Student-1L-Base | 0.8347 ± 0.0017 | 0.8348 ± 0.0021 | 0.8347 ± 0.0021 | 0.8340 ± 0.0018 | **0.8303 ± 0.0014** |
| 多源复合干扰 (`combined`) | **CardioDistill-1L** | **0.8357 ± 0.0005** | **0.8362 ± 0.0008** | **0.8364 ± 0.0015** | **0.8352 ± 0.0028** | 0.8291 ± 0.0055 |

| 运行时 / 产物形态 | 模型或运行库体积 | Logits 最大绝对误差 | 解析型 Grad-CAM++ 最大误差 | 实测单条延迟 |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch CPU（Teacher-12L） | 2,967,685 参数 | 基准参考 | — | 11.17 ms |
| PyTorch CPU（CardioDistill-1L） | 742,405 参数 | 基准参考 | 基准参考 | 5.48 ms |
| `student_1l_cardiodistill.onnx` (ORT CPU) | `2,914.4 KB` | **`7.15e-07`** | **`3.53e-05` (`< 5e-4`)** | CLI 含加载 `290.05 ms` |
| `student_1l_baseline.onnx` (ORT CPU) | `2,914.4 KB` | **`3.58e-07`** | — | 与 PyTorch 数值对齐 |
| 浏览器离线 `onnxruntime-web/wasm` | `2.85 MB` ONNX + `14.16 MB` WASM | 与本地 ONNX 一致 | 无自动求导闭式实时计算 | **`17.2–20.9 ms`** |

<p align="center">
  <img src="paper/figures/fig4_ablation_leads.png" alt="消融与多导联配置对比" width="32%"/>
  <img src="paper/figures/fig5_noise_robustness.png" alt="可穿戴噪声退化曲线" width="32%"/>
  <img src="paper/figures/fig6_waveform_attribution.png" alt="1D Grad-CAM++ 波形归因示例" width="32%"/>
</p>

---

## ⚖️ 诚实研究边界与后续方向

1. **单导联客观物理上界**：仅靠 Lead I 仍较 12 导联教师（`0.9115`）存在约 `7.6` 个百分点 Macro-AUROC 差距（`0.8357` vs `0.9115`）；实验表明增加单路正交导联组成 `I + II` 可立刻将 AUROC 推高至 `0.8852–0.8856`，弥补与同种子 12 导联教师（`0.9148`）间约 `63%–64%` 的差距，是最具性价比的双电极穿戴硬件方案。
2. **100 Hz 奈奎斯特限制与强高频噪声敏感性**：在 `100 Hz` 采样率下 50 Hz 工频恰位于奈奎斯特边界；由于蒸馏全程基于洁净波形，在 `5 dB` 近奈奎斯特 50 Hz（`0.8174 ± 0.0172` vs `0.8266 ± 0.0031`）与强烈肌电突发下，蒸馏学生退化快于基线。未来在 `250–512 Hz` 真实硬件降采样前执行硬件/数字陷波滤波，并引入类似 **Noisy Student** 思路的带噪一致性蒸馏，有望补齐该短板。
3. **概率校准（ECE）漂移**：软标签响应蒸馏抬升了预测置信度锐度（ECE `0.0220 → 0.0427`），后续需在验证集上补充温度缩放后校准以输出可靠风险概率。
4. **队列域偏移与外部跨中心验证**：PTB-XL 采集自欧洲医疗中心临床静息设备；虽然系统已打通 Apple Watch 512 Hz CSV 本地离线推理，但仍缺少独立外部临床队列（如 **CPSC2018**）与真实多中心穿戴随访数据的跨中心评估。

---

## 🗂️ 给评阅老师的仓库结构导览地图

```text
CardioDistill/
├── paper/
│   ├── 102400225_邱青鹏_医学人工智能导论.docx  # 📄 排版成品 Word 课程论文（含 4 张三线表、7 幅插图、16 篇规范文献）
│   ├── course_paper.md                     # 课程论文 Markdown 原稿
│   └── figures/fig1..fig7.png              # 300 DPI 架构、主实验、ROC、消融、噪声曲线、波形归因与工作台高分插图
├── docs/assets/
│   ├── hero-banner.svg                     # 动态 SVG 顶部封面横幅
│   ├── cardiodistill-explainer-zh.mp4      # 🎬 02:22 全流程配音剪辑讲解视频（逐词实时字幕 · 8.47 MB）
│   ├── cardiodistill-explainer-zh.srt      # 📝 视频逐词/分句同步字幕文件（33 条字幕）
│   ├── workbench-demo.gif                  # 全工作台动态预览图（1.00 MB）
│   ├── apple-watch-import.gif              # Apple Watch 512Hz 离线导入动态图（0.44 MB）
│   └── noise-stress-demo.gif               # 校准噪声实验室动态图（0.31 MB）
├── src/cardiodistill/
│   ├── models/multiscale_resnet1d.py       # 多尺度 SE-ResNet-1D 骨干与训练期 FeatureProjector
│   ├── training/distillation.py            # ConfidenceGatedDualKDLoss 核心蒸馏损失实现
│   ├── explain/gradcam1d.py                # PyTorch 1D Grad-CAM++ 与闭式解析等价实现
│   ├── explain/signal_metrics.py           # Pan-Tompkins QRS R 波检测、BPM、SDNN、RMSSD 与信噪比估算
│   ├── robustness/noise.py                 # 四类可穿戴伪影的 ±0.2 dB 精确校准注入器
│   ├── data/{ptbxl.py, ecg_io.py}          # 严格零患者泄漏划分 + Apple Watch / CSV / WFDB 通用解析器
│   └── cli.py                              # `cardiodistill predict` 独立命令行工具
├── backend/app.py                          # FastAPI 实时 CPU/GPU 推理服务（含 `/api/health`, `/cases`, `/analyze`, `/metrics`）
├── frontend/
│   ├── src/engine/                         # 纯 TypeScript 浏览器离线 ONNX WASM 推理、解析、QRS 计算与噪声引擎
│   ├── src/components/                     # MonitorView · DistillView · NoiseLabView · ImportModal
│   └── dist/                               # 已打包静态资源（含 2.85 MB ONNX 与 14.16 MB 精简 WASM，免装 Node.js / Python）
├── checkpoints/                        # 已收录 Teacher-12L、Baseline-1L、CardioDistill-1L 标准权重及 ONNX 文件
├── demo_assets/cases.json              # 12 例匿名 Fold-10 真实测试波形（零数据集开箱即用）
├── scripts/                            # 训练、导出 ONNX、生成 300 DPI 图表、生成 Word 论文与一键启动脚本
└── tests/                              # test_core.py + test_api.py + test_onnx_and_io.py（25 项测试全通）
```

---

## 🚀 三种零门槛体验方式与 CLI 实测

### 方式一：纯浏览器离线运行（无需 Python · 数据不离开本地）

`frontend/dist/` 已打包好自包含 ONNX 模型、`14.16 MB` 精简 WebAssembly 运行时、12 例匿名测试波形与 30 秒 512 Hz Apple Watch 示例 CSV。用任意静态服务器托管 `frontend/dist/` 即可体验：

```bash
cd frontend
npx vite preview --host 127.0.0.1 --port 4173
```

打开浏览器后点击右上角 **导入波形**，或直接将任意心电 `.csv` / `.txt` / `.json` 拖入窗口，即可完成 10 秒滑窗切片与本地毫秒级分析。

### 方式二：Windows 一键启动完整 Python 工作台（支持 PyTorch / 离线 ONNX 双引擎热切）

需要 Python 3.10+。仓库已附带标准模型权重与打包好的前端资源，**克隆后无需下载 1.8 GB 的 PTB-XL 数据集，也无需安装 Node.js**：

```powershell
git clone https://github.com/qqp666/CardioDistill.git
cd CardioDistill
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"

# 一键启动 FastAPI 服务并自动打开 http://127.0.0.1:8000
powershell -ExecutionPolicy Bypass -File scripts/start_app.ps1
```

### 方式三：命令行工具直接筛查手表/心电文件

```bash
cardiodistill predict frontend/public/sample_apple_watch_ecg.csv --start-sec 5
```

真实运行输出示例：

```text
CardioDistill Screening Report (ONNX · 290.05 ms)
File: frontend\public\sample_apple_watch_ecg.csv | Format: apple_health | fs=512.0 Hz | Duration=30.0s | Window=5.0s..15.0s
Physiology: HR=66.4 BPM | RR=904.0 ms | SDNN=24.6 ms | Quality=moderate (SNR~3.28 dB)
Superclass Probabilities:
  正常心电图 (NORM)         0.3%
  心肌梗死 (MI)           99.3% <-- Focus
  ST/T 改变 (STTC)       2.7%
  传导障碍 (CD)            4.5%
  心室肥厚 (HYP)           0.3%
1D Grad-CAM++ Top Windows (MI): [9.20s-9.55s peak=1.00], [8.37s-8.51s peak=0.93], [0.13s-0.34s peak=0.92]
Disclaimer: Research & educational screening tool only — NOT for clinical diagnosis.
```

<details>
<summary><b>⚙️ 点击展开：从零下载 PTB-XL 数据集、重跑全部 22 组实验、导出 ONNX 与重新生成论文脚本</b></summary>

```powershell
# 1. 下载并预处理 PTB-XL 100 Hz 数据集（自动检验跨折患者零重叠）
python scripts/download_ptbxl.py

# 2. 在 GPU 上复现全部 3 种子主实验、消融实验、多导联对比与 4 类噪声评测
python scripts/run_experiments.py

# 3. 导出匿名演示样本、ONNX 模型（需额外安装 onnx）与一致性检验
pip install onnx
python scripts/export_demo_assets.py --device cpu
python scripts/export_onnx.py

# 4. 生成全部 300 DPI 论文图表与排版 Word 课程论文
python scripts/generate_figures.py
python scripts/build_paper_docx.py

# 5. 运行全量 25 项自动化测试
pytest tests/test_core.py tests/test_api.py tests/test_onnx_and_io.py -q
```

</details>

---

## ❓ 课程评阅与答辩高频 Q&A

<details>
<summary><b>Q1：单导联蒸馏后 AUROC 只比基线高一点，为什么还要做双层门控蒸馏？</b></summary>

在物理只给 1 路肢体导联（Lead I）时，后壁/前壁心梗的空间信息本就存在物理缺失，单靠知识蒸馏不可能违背信息论达到 12 导联的 `0.9115`（差距约 `7.6` 个百分点）。但实验中：**（1）三随机种子 AUROC 方差从 `±0.0017` 收敛到 `±0.0005`（稳定性提升 70.6%）**；**（2）单导联 Macro-F1 与 STTC 均达到最佳（`0.6172` 与 `0.8803`）**；**（3）模型权重完全同尺寸（0.74M），推理无任何额外计算代价**。更重要的是，我们用真实实验诚实界定了单导联的信息上限与 `I+II` 双导联的工程甜点（`0.8852–0.8856`，弥补单导联基线与同种子教师间约 `63%–64%` 的差距）。

</details>

<details>
<summary><b>Q2：怎么保证训练集和测试集没有把同一位患者的不同心电分到一起导致“数据泄漏虚高”？</b></summary>

严格遵循 PTB-XL 官方患者分层 `strat_fold`：1–8 折作训练、9 折作验证、10 折作测试，并在 `src/cardiodistill/data/ptbxl.py` 的 `verify_patient_splits()` 中显式执行集合交集断言（已纳入 `pytest` 单元测试），确保 `14,823 / 1,917 / 1,877` 位患者两两交集严格为 `0`。

</details>

<details>
<summary><b>Q3：浏览器里没有 PyTorch 自动求导引擎，1D Grad-CAM++ 热力图难道是假动画吗？</b></summary>

不是假动画。我们利用 `MultiScaleSEResNet1D` 末层卷积输出与线性分类头之间存在全局均值池化 + 最大池化（GAP + GMP）的数学结构，推导出梯度闭式解析解并在 TypeScript 中逐点实现，经 `tests/test_onnx_and_io.py` 实测与 PyTorch 原生 `autograd` 版 `GradCAM1DPlusPlus` 在全五类上的最大绝对误差仅为 `3.53e-5`（远低于 `5e-4` 验收阈值）。

</details>

<details>
<summary><b>Q4：在 100 Hz 采样率下，为什么 50 Hz 工频噪声没有因为混叠直接变成 0？</b></summary>

因为信号学上恰好处于奈奎斯特频率 `fs/2 = 50 Hz` 的纯正弦波在零相位下会退化或恒为零。因此 `src/cardiodistill/robustness/noise.py` 与前端 `noise.ts` 均采用更符合真实电网波动的 `49.4–49.8 Hz + 48.5 Hz` 幅度调制干扰模型，确保在 `100 Hz` 采样率下构造真实有效的带边高频压力测试，并在论文与文档中予以透明说明。

</details>

---

## 📜 开源协议与引用

本项目基于 [MIT License](LICENSE) 开源发布，PTB-XL 数据引用遵循 PhysioNet 官方授权协议。课程论文原文见 [《基于置信度门控跨导联蒸馏的单导联心电筛查与离线归因》](paper/102400225_邱青鹏_医学人工智能导论.docx)，学术引用元数据见 [CITATION.cff](CITATION.cff)。
