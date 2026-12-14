# 基于置信度门控跨导联蒸馏的单导联心电筛查与离线归因

**课程名称**：《医学人工智能导论》课程研究论文与系统实践  
**开源代码与交互平台**：CardioDistill（MIT License），https://github.com/qqp666/CardioDistill

---

**摘要**：智能手表等可穿戴设备通常只采集一路等效于 Lead I 的心电信号，对心肌梗死（MI）、ST/T 改变（STTC）和传导障碍（CD）等依赖空间投影的异常，判别能力明显弱于临床 12 导联心电图。本文实现了开源单导联心电筛查系统 CardioDistill。系统以多尺度通道注意力残差网络为共同骨干，先训练 12 导联教师模型（2.97M 参数），再通过温度缩放响应蒸馏与训练期特征投影对齐，把空间表征迁移到仅输入 Lead I 的学生模型（0.74M 参数）。教师在难分病例上也会误判，因此本文按教师预测与真实标签的一致程度为每个样本设置门控权重，以降低负迁移。在患者互斥划分的 PTB-XL v1.0.3 数据集上进行三随机种子实验，学生模型 Macro-F1 由无蒸馏基线的 0.6130 提高到 0.6172，STTC 的 AUROC 达到 0.8803，Macro-AUROC 的种子间标准差由 0.0017 降至 0.0005，CPU 单条推理耗时 5.48 ms。工程上，本文推导出适用于 GAP+GMP 分类头的闭式 1D Grad-CAM++，使浏览器在没有自动求导的条件下也能完成波形归因，并支持 Apple Watch 心电 CSV 的本地离线分析。实验同时表明，响应蒸馏会使校准误差升高，在 5 dB 强高频噪声下蒸馏模型的退化也快于基线。

**关键词**：单导联心电图；跨导联知识蒸馏；多标签分类；一维 Grad-CAM++；可穿戴设备

---

**Abstract**: Smartwatches and other wearables usually record a single Lead I signal, so their ability to detect spatially dependent abnormalities such as myocardial infarction (MI), ST/T changes (STTC), and conduction disturbances (CD) is clearly weaker than that of the clinical 12-lead ECG. This paper presents CardioDistill, an open-source single-lead ECG screening system. A 12-lead teacher (2.97M parameters) built on a multi-scale squeeze-and-excitation residual backbone transfers its knowledge to a Lead I student (0.74M parameters) through temperature-scaled response distillation and training-only feature alignment. Because the teacher also errs on ambiguous cases, each sample receives a gate weight based on teacher-label agreement to reduce negative transfer. In three-seed experiments on patient-disjoint PTB-XL v1.0.3 splits, the student raises Macro-F1 from 0.6130 to 0.6172, reaches an STTC AUROC of 0.8803, lowers the cross-seed standard deviation of Macro-AUROC from 0.0017 to 0.0005, and runs in 5.48 ms per recording on CPU. We also derive a closed-form 1D Grad-CAM++ for GAP+GMP classifier heads, which enables waveform attribution in the browser without automatic differentiation and supports local offline analysis of Apple Watch ECG CSV files. The experiments also show two limitations: response distillation increases calibration error, and the distilled model degrades faster than the baseline under strong 5 dB high-frequency noise.

**Keywords**: Single-Lead ECG; Cross-Lead Knowledge Distillation; Multi-Label Classification; 1D Grad-CAM++; Wearable Devices

---

## 1 引言

临床常规静息心电图同步记录 12 个导联，而智能手表通常只提供一路信号，大致等效于标准肢体导联 Lead I。Lead I 反映左右上肢之间的电位差。下壁心肌梗死的改变主要见于 II、III、aVF 导联，前间壁缺血和部分传导阻滞则更依赖胸前导联 V1–V6[1,2]。因此，直接用单导联波形训练端到端模型，在心肌梗死和传导障碍上的判别力会明显落后，不同随机初始化之间的结果波动也更大。日常佩戴引入的基线漂移、肌电干扰和工频耦合，还会进一步削弱预测的可靠性。

模型轻量化之外，系统若要在非临床场景中试用，还需解决两个问题。一是可解释性。如果系统只给出“心肌梗死 86%”这样的数字，使用者无法判断模型依据的是异常 ST 段，还是一段肌电伪影。二是隐私与部署门槛。心电属于敏感生理数据，不宜要求用户把 Apple Watch 导出的波形上传到远端服务器；而评阅者如果必须先配置 Python 和 PyTorch，再下载约 1.8 GB 的 PTB-XL 数据集，系统也难以被实际检验。

针对上述问题，本文设计并实现了 CardioDistill。训练阶段先用 12 导联心电训练教师网络，再将其多标签概率分布和隐层特征同时蒸馏给单导联学生网络；训练完成后移除教师和特征投影层，推理端只保留学生网络。考虑到教师在难分的多标签病例上也会出错，本文在蒸馏损失中加入按教师与真实标签一致程度调节的样本门控。

本文的主要工作有三点。第一，提出置信度门控双层跨导联蒸馏方法，在不增加推理开销的前提下，提高单导联模型的 Macro-F1 和训练稳定性。第二，在零患者重叠划分下完成三随机种子对比、门控与温度消融、导联配置对比和四类校准噪声测试，同时报告收益和失效边界。第三，利用骨干末层 GAP+GMP 接线性层的结构，推导出闭式 1D Grad-CAM++，把约 2.85 MB 的 ONNX 模型和归因计算部署到浏览器 WebAssembly 中。系统在断网条件下也能读取 Apple Watch 512 Hz 心电 CSV，并在约 20 ms 内给出归因与节律指标。项目代码、模型权重与使用说明已公开于 https://github.com/qqp666/CardioDistill 。

## 2 相关工作

深度神经网络在自动心电分析上已接近临床医师水平，但这些结果大多建立在完整导联或单一心律任务上。Ribeiro 等[3]在超过两百万条 12 导联记录上训练残差卷积网络，六类常见异常的识别水平与心内科医师相当；Hannun 等[4]则面向动态单导联心电构建了一维深度残差网络，证明单导联在 12 类心律失常监测上可以做到高灵敏度。多标签诊断的公开基准主要来自 Wagner 等[1]发布的 PTB-XL 数据集（21,799 条 10 秒 12 导联记录），以及 Strodthoff 等[2]建立的十折患者互斥评测协议。Strodthoff 等的对比显示，一维残差结构（如 ResNet-1D、xResNet-1D）在 PTB-XL 五大诊断超类上表现稳定，而单导联输入与全导联之间存在明显的诊断差距。

知识蒸馏方面，Hinton 等[5]提出用温度缩放软化教师输出，把类间相似性迁移给小模型；Romero 等[6]在 FitNets 中引入中间层特征回归，使较窄的学生网络对齐教师的隐空间表征。在骨干设计上，He 等[7]的残差连接解决了深层退化，Hu 等[8]的通道注意力（SE）则让卷积层能按通道重新加权不同频段和形态的响应。不过，把标准分类蒸馏直接用于多标签心电会遇到一个问题：单条记录常同时带有 MI、STTC 或 CD 等多个标签，教师模型也会在边界病例上出错。如果不加筛选地全部对齐，学生会继承这些错误。

可解释性与可靠性研究为系统落地提供了另一组工具。Selvaraju 等[9]的 Grad-CAM 用末层特征图梯度的全局均值生成热力图，Chattopadhay 等[10]的 Grad-CAM++ 引入高阶梯度像素加权，在一张图或一段信号里存在多个异常周期时定位更准。节律指标提取方面，Pan 与 Tompkins[11]的带通滤波、差分、平方与滑动积分算法至今仍常用于轻量级 QRS 检测，可稳定计算心率（BPM）和心率变异性（SDNN）。关于概率输出是否可信，Guo 等[12]指出深度网络普遍存在置信度失校准，因此在医疗辅助筛查中有必要评估期望校准误差（ECE）。本文在这些方法的基础上，补充了多标签门控蒸馏和无自动求导环境下的闭式 1D Grad-CAM++ 实现。

## 3 数据集与方法设计

### 3.1 PTB-XL 数据划分与患者互斥校验

实验使用 PhysioNet 平台[13]发布的公开数据集 PTB-XL v1.0.3[1]的 100 Hz 版本，每条心电长 10 秒，张量尺寸为 $12 \times 1000$。按官方基准规则[2]，仅保留 `scp_statements.csv` 中 `diagnostic == 1` 的诊断声明，聚合为五个诊断超类的多标签向量 $\mathbf{y} \in \{0, 1\}^5$：正常心电图（NORM）、心肌梗死（MI）、ST/T 改变（STTC）、传导障碍（CD）和心室肥厚（HYP）。过滤掉无有效诊断超类的条目后，21,799 条原始记录剩余 21,388 条有效样本，对应 18,617 例独立患者，无缺失值。

心电模型评测中常见的偏差来源是按记录随机切分。这样同一位患者不同时间的检查会同时出现在训练集和测试集，模型可借助个体波形特征获得虚高的分数。本文严格按 PTB-XL 官方患者分层 `strat_fold` 划分：Fold 1–8 作训练集（17,084 条 / 14,823 例患者），Fold 9 作验证集用于早停和 F1 阈值搜索（2,146 条 / 1,917 例），Fold 10 锁定为最终测试集（2,158 条 / 1,877 例）。代码中的 `verify_patient_splits` 函数已纳入自动化测试，显式校验三个集合两两之间的患者 ID 交集严格为 0。全集五大超类正样本数分别为 NORM 9,514、MI 5,469、STTC 5,235、CD 4,898、HYP 2,649（测试集对应 963、550、521、496、262）。预处理仅做逐记录、逐导联的沿时间轴 $z$-score 标准化，并截断至 $[-10, 10]$ 标准差，以免极端伪差导致梯度异常。

### 3.2 多尺度通道注意力骨干网络

心电波形跨度很大：QRS 综合波尖锐短暂，通常只有 40–100 ms；P 波、ST 段和 T 波则宽缓得多，持续 120–300 ms。单一尺寸的一维卷积核难以在第一层同时兼顾这两类特征。因此教师和学生共用同一套可伸缩骨干 `MultiScaleSEResNet1D`。

前端采用四分支并行茎层 `MultiScaleStem1D`，卷积核尺寸分别为 $k \in \{3, 7, 15, 31\}$，在 100 Hz 采样率下对应 30 ms 到 310 ms 的局部感受野，拼接后经 BatchNorm1d 与 GELU 输出。后面接 4 级一维残差块，卷积核依次为 $7, 7, 5, 5$，后三级步长为 2 做时间下采样，通道数按 $C \to C \to 2C \to 4C \to 8C$ 逐级倍增；每级残差块末端接入一个压缩比 $r=8$ 的通道注意力模块 `SEBlock1D`[8]，动态调整各通道权重。对末级特征图 $\mathbf{F} \in \mathbb{R}^{B \times 8C \times L'}$（$L'=125$）并行做全局平均池化（GAP）和全局最大池化（GMP），拼接为 $16C$ 维表征向量 $\mathbf{h}$，再经 Dropout 和线性层输出 5 类原始对数几率（Logits）。

12 导联教师设基础通道数 $C=64$，总参数量 2,967,685，表征维度 1,024；单导联学生设 $C=32$，总参数量 742,405，表征维度 512，参数量比教师减少 74.98%。

### 3.3 置信度门控双层跨导联知识蒸馏

![图 3-1 CardioDistill 置信度门控双层跨导联知识蒸馏架构图](figures/fig1_architecture.png)

训练流程见图 3-1。同一患者的 12 导联张量 $\mathbf{x}^{(12)} \in \mathbb{R}^{12 \times 1000}$ 送入参数冻结的教师网络，产出教师 logits $\mathbf{z}^T$ 与 1,024 维表征 $\mathbf{h}^T$；只抽出 Lead I 构成的 $\mathbf{x}^{(1)} \in \mathbb{R}^{1 \times 1000}$ 送入学生网络，产出 $\mathbf{z}^S$ 与 512 维表征 $\mathbf{h}^S$。

跨导联蒸馏需要处理两个问题。第一，单导联学生看不到另外 11 路导联，仅靠 0/1 硬标签难以学到不同异常之间的共现关系。第二，12 导联教师本身也会误判，其测试集 Macro-F1 为 0.7151。如果对所有样本同等对齐，教师的错误置信度会直接传递给学生。

针对第二个问题，本文对第 $i$ 个训练样本计算冻结教师预测概率 $\sigma(\mathbf{z}_i^T)$ 与真实多标签 $\mathbf{y}_i \in \{0, 1\}^5$ 的平均绝对分歧，构造样本级门控权重 $g_i$：

$$
g_i = \text{clip}\left(1 - \frac{1}{K} \sum_{k=1}^{K} \left| \sigma(z_{i,k}^T) - y_{i,k} \right|,\; g_{\min},\; 1.0\right)
$$

其中 $K=5$，下限设为 $g_{\min}=0.2$ 以保留弱正则项。教师与临床标注一致时，$g_i$ 接近 1，蒸馏信号完整保留；教师判断偏离标注时，$g_i$ 随之降低，以减少负迁移。

在输出层，由于心电多标签之间彼此独立、允许共病，不能照搬单分类 Softmax 交叉熵，而是逐类别施加温度为 $\tau$ 的 Sigmoid 响应蒸馏损失，并乘以门控 $g_i$ 与梯度补偿因子 $\tau^2$：

$$
\mathcal{L}_{\text{resp}} = \frac{1}{N} \sum_{i=1}^{N} g_i \cdot \tau^2 \cdot \frac{1}{K} \sum_{k=1}^{K} \text{BCE}_{\text{logits}}\left(\frac{z_{i,k}^S}{\tau},\; \sigma\left(\frac{z_{i,k}^T}{\tau}\right)\right)
$$

在特征层，仅在训练阶段使用一个两层线性-LayerNorm-GELU 非线性投影头 $\psi(\cdot)$，把 512 维 $\mathbf{h}_i^S$ 映射到 1,024 维，与冻结教师表征分别做 L2 归一化后，联合约束方向（余弦距离）与欧氏距离（均方误差）：

$$
\tilde{\mathbf{h}}_i^S = \frac{\psi(\mathbf{h}_i^S)}{\|\psi(\mathbf{h}_i^S)\|_2}, \quad \tilde{\mathbf{h}}_i^T = \frac{\mathbf{h}_i^T}{\|\mathbf{h}_i^T\|_2}
$$

$$
\mathcal{L}_{\text{feat}} = \frac{1}{N} \sum_{i=1}^{N} g_i \left[ \left(1 - \langle \tilde{\mathbf{h}}_i^S, \tilde{\mathbf{h}}_i^T \rangle\right) + \frac{1}{D_T}\|\tilde{\mathbf{h}}_i^S - \tilde{\mathbf{h}}_i^T\|_2^2 \right]
$$

最终学生总损失由硬标签二元交叉熵、响应蒸馏和特征对齐三项相加：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\mathbf{z}^S, \mathbf{y}) + \lambda_{\text{resp}} \mathcal{L}_{\text{resp}} + \lambda_{\text{feat}} \mathcal{L}_{\text{feat}}
$$

主实验中取 $\tau=2.0$、$\lambda_{\text{resp}}=1.0$、$\lambda_{\text{feat}}=0.5$。训练结束后，教师模型和特征投影头 $\psi$ 全部移除，部署时只保留 0.74M 参数的学生网络。

### 3.4 闭式解析型 1D Grad-CAM++、节律提取与噪声校准

常规 1D Grad-CAM++[10]需要依赖深度学习框架执行反向传播来求目标类别对末层卷积特征图的梯度。这在 Python 服务端不成问题，但一旦把模型导出为 ONNX 放进浏览器 WebAssembly 运行时，推理引擎只执行前向计算，没有自动求导图。此时要么放弃归因，要么把数据传回后端计算。

学生模型的末层结构提供了绕开反向传播的条件：末级卷积 `stage4` 输出特征图 $\mathbf{A} \in \mathbb{R}^{C \times T}$（$C=256, T=125$）之后，只经过 GAP 与 GMP 拼接，再通过单个线性分类头 $\mathbf{W} \in \mathbb{R}^{5 \times 2C}$ 输出第 $c$ 类 logit $z_c$。因此 $z_c$ 对特征图任意通道 $k$、时刻 $t$ 的偏导存在精确的闭式解：

$$
\frac{\partial z_c}{\partial A_{k,t}} = \frac{W_{c,k}}{T} + W_{c, C+k} \cdot I\left(t = \arg\max_{\tau} A_{k,\tau}\right)
$$

其中 $I(\cdot)$ 为指示函数，仅在各通道最大值所在时间步取 1，其余时刻取 0。将这一解析梯度直接代入 Grad-CAM++ 的二阶与三阶梯度加权公式，再按与 PyTorch `F.interpolate(..., mode="linear", align_corners=False)` 完全一致的坐标映射插值回 1000 点并归一化至 $[0, 1]$，即可在纯前向推理环境下算出等价的热力归因。工程实现时只需让 ONNX 模型同步输出 `(logits, stage4_map)`，并把线性头权重 $\mathbf{W}$ 写入随附的 `model_meta.json`。实测显示，该闭式解与 PyTorch 原生 `autograd` 版本在全部五个类别上的最大绝对误差为 $3.53 \times 10^{-5}$，远低于 $5 \times 10^{-4}$ 的单测验收阈值。

波形生理指标则沿用 Pan-Tompkins 流程[11]：对单导联波形施加 5–15 Hz 三阶零相移 Butterworth 带通滤波，经差分、平方与 150 ms 滑动积分定位 R 峰并精修至局部极值，据此输出心率（BPM）、平均 RR 间期、SDNN 与带内信噪比估算。这套算法在 Python 后端和前端 TypeScript 中各有一份对齐实现，保证离线和在线模式输出一致。

为了量化可穿戴伪影的影响，本文还实现了四类按逐导联信号方差严格标定信噪比（偏差控制在 ±0.2 dB 内）的噪声注入器：呼吸基线漂移（0.15–0.38 Hz 双正弦合成）、肌电突发伪影（20–45 Hz 带通高斯噪声叠加高斯突发包络）、近奈奎斯特工频耦合干扰，以及三者按 0.45:0.35:0.20 标准差加权的复合干扰。这里有一个必须交代的信号学细节：PTB-XL 采样率为 100 Hz，50 Hz 正好踩在奈奎斯特频率 $f_s/2$ 上，纯 50 Hz 正弦波在某些初相下会直接退化为零。为了构造真实有效的带边高频压力测试，代码采用 49.4–49.8 Hz 调幅主频叠加 48.5 Hz 边带来模拟电网波动与混叠耦合。

## 4 实验设置与结果分析

### 4.1 实验环境与训练协议

所有训练与离线基准测试在本地工作站完成，硬件为 NVIDIA GeForce RTX 4060 Laptop GPU（8,188 MiB 显存），软件环境为 PyTorch 2.6.0+cu124，训练开启自动混合精度（AMP）。优化器统一使用 AdamW（初始学习率 $1.2 \times 10^{-3}$，权重衰减 $10^{-4}$，梯度范数裁剪 2.0），配合余弦退火调度，批大小 128，最大训练 28 轮，按验证集 Fold 9 的 Macro-AUROC 早停（Patience 为 7 轮）。所有模型的五类二值分类阈值都在验证集 Fold 9 上网格搜索后锁定，再在 Fold 10 测试集上一次性汇报指标。主对比实验固定三个随机种子：42、1024 与 2025。

### 4.2 三随机种子主实验对比

**表 4-1 PTB-XL Fold 10 测试集三随机种子主实验性能对比（均值 ± 标准差）**

| 模型配置 | 参数量 | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE | NORM | MI | STTC | CD | HYP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Teacher-12L（上限） | 2,967,685 | 0.9115 ± 0.0029 | 0.7812 ± 0.0018 | 0.7151 ± 0.0010 | 0.0330 ± 0.0091 | 0.9418 | 0.9256 | 0.9308 | 0.9239 | 0.8355 |
| Student-1L-Base（基线） | 742,405 | 0.8347 ± 0.0017 | 0.6496 ± 0.0020 | 0.6130 ± 0.0065 | 0.0220 ± 0.0077 | 0.8884 | 0.7892 | 0.8775 | 0.8158 | 0.8026 |
| Student-1L-RespKD | 742,405 | **0.8370 ± 0.0010** | **0.6513 ± 0.0030** | 0.6167 ± 0.0009 | 0.0453 ± 0.0101 | **0.8894** | **0.7893** | 0.8795 | **0.8235** | 0.8032 |
| Student-1L-FeatKD | 742,405 | 0.8358 ± 0.0008 | 0.6498 ± 0.0030 | 0.6119 ± 0.0017 | **0.0267 ± 0.0045** | 0.8864 | 0.7873 | 0.8788 | 0.8222 | **0.8043** |
| **CardioDistill-1L（本文）** | **742,405** | 0.8357 ± **0.0005** | 0.6489 ± 0.0016 | **0.6172 ± 0.0028** | 0.0427 ± 0.0181 | 0.8867 | 0.7875 | **0.8803** | 0.8216 | 0.8025 |

![图 4-1 五类心电异常与宏平均 AUROC 三随机种子柱状对比图](figures/fig2_main_comparison.png)

![图 4-2 PTB-XL Fold 10 测试集五大诊断超类 ROC 曲线对比图](figures/fig3_roc_curves.png)

表 4-1、图 4-1 和图 4-2 首先说明，单导联 Lead I 与 12 导联教师之间存在约 7.6 个百分点的 Macro-AUROC 差距（0.8357 对 0.9115）。这一差距由导联数量决定，知识蒸馏无法补出下壁或前间壁缺失的电位投影。

在这一上界之内，跨导联蒸馏的收益主要体现在两个方面。第一，三种引入教师监督的方案（`RespKD`、`FeatKD`、`CardioDistill-1L`）在 Macro-AUROC 上全部高于无蒸馏基线（0.8357–0.8370 对 0.8347），其中传导障碍（CD）受益最直接：`RespKD` 从 0.8158 提高到 0.8235（+0.0077），`CardioDistill-1L` 提高到 0.8216（+0.0058）；ST/T 改变（STTC）的单导联最高值 0.8803 由 `CardioDistill-1L` 取得。第二，单路与双路蒸馏各有侧重：`Student-1L-RespKD` 的排序指标最好（Macro-AUROC 0.8370、Macro-AUPRC 0.6513），加入特征对齐和门控的 `CardioDistill-1L` 取得了单导联最高的阈值决策指标 Macro-F1（0.6172），并把三随机种子 Macro-AUROC 标准差降到 ±0.0005，比基线的 ±0.0017 低 70.6%。推理参数量和耗时不变，而种子间波动更小，说明模型对初始化更不敏感。需要说明的是，三个种子只能粗略估计标准差，各方案之间 0.001 量级的 AUROC 差异不宜过度解读。

蒸馏也有代价。无蒸馏基线和纯特征对齐的预期校准误差都很低（ECE 分别为 0.0220 和 0.0267），只要加上软标签响应蒸馏，ECE 就会抬升到 0.0427–0.0453。温度软化目标改变了输出概率的锐度，这是响应蒸馏的常见副作用[12]；如果后续要输出严格校准的风险概率，必须在验证集上补做一步后处理温度缩放。

### 4.3 消融实验与多导联配置对比

**表 4-2 蒸馏机制、温度超参及不同导联输入配置消融实验（Seed = 42, Fold 10）**

| 实验分组 | 输入导联 | 置信门控 | 温度 $\tau$ | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE | MI AUROC | STTC AUROC |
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

![图 4-3 消融实验与不同导联配置跨导联蒸馏收益分析图](figures/fig4_ablation_leads.png)

表 4-2 和图 4-3 回答了两个设计选择问题和一个硬件选型问题。

先看门控和温度。去掉置信度门控（`NoGate`）后，Macro-AUROC 从 0.8360 降至 0.8349，Macro-F1 从 0.6183 降至 0.6162。但 `NoGate` 的 ECE（0.0480）反而略低于完整模型（0.0512），STTC AUROC 也略高（0.8811 对 0.8805）。消融只用了单个种子，上述差异与表 4-1 中的种子间波动处于同一量级，因此只能说门控对判别指标有小幅正向作用，尚不足以作为确定结论。温度方面，$\tau=1.0$ 时 Macro-F1 降至 0.6072；$\tau=4.0$ 时 AUROC 仅高 0.0003，ECE 却升至 0.0649；综合来看 $\tau=2.0$ 较为均衡。

导联对比的结果更明显。同样只用一路信号，把采集位置从 Lead I 换成沿心脏长轴方向的 Lead II，基线 Macro-AUROC 提高约 1.4 个百分点。加入跨导联蒸馏后，`Lead-II-CardioDistill` 的 Macro-AUROC（0.8493 对 0.8481）、Macro-F1（0.6380 对 0.6261）、MI（0.8240 对 0.8202）和 STTC（0.8828 对 0.8800）均高于 `Lead-II-Base`，CD 则基本持平（0.8701 对 0.8707）。如果再增加一路电极组成 I+II 双导联，Macro-AUROC 升至 0.8852–0.8856，弥补了单导联基线（0.8340）与同种子 12 导联教师（0.9148）之间约 63%–64% 的差距；其中 `2-Lead-CardioDistill` 的 MI AUROC 为 0.8725，Macro-F1 为 0.6746。

由此可以得出本文的工程判断：蒸馏能为单导联带来稳定但幅度有限的收益，增加一路导联的效果要大得多。面向高危人群的院外随访设备，从单导联升级到 I+II 双导联，比在 Lead I 上继续加深网络更值得投入。

### 4.4 可穿戴噪声压力测试与端侧推理效率

**表 4-3 四类可穿戴物理校准噪声下的三随机种子 Macro-AUROC 退化对比**

| 噪声类型 | 模型 | Clean | 20 dB | 15 dB | 10 dB | 5 dB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 呼吸基线漂移 | Student-1L-Base | 0.8347 ± 0.0017 | 0.8350 ± 0.0015 | 0.8352 ± 0.0016 | 0.8349 ± 0.0017 | 0.8331 ± 0.0015 |
| 呼吸基线漂移 | **CardioDistill-1L** | **0.8357 ± 0.0005** | **0.8361 ± 0.0005** | **0.8362 ± 0.0006** | **0.8360 ± 0.0009** | **0.8347 ± 0.0013** |
| 肌电突发伪影 | Student-1L-Base | 0.8347 ± 0.0017 | 0.8349 ± 0.0016 | 0.8346 ± 0.0013 | **0.8329 ± 0.0010** | **0.8272 ± 0.0010** |
| 肌电突发伪影 | CardioDistill-1L | **0.8357 ± 0.0005** | **0.8358 ± 0.0006** | **0.8351 ± 0.0017** | 0.8324 ± 0.0033 | 0.8249 ± 0.0056 |
| 50 Hz 工频耦合 | Student-1L-Base | 0.8347 ± 0.0017 | 0.8347 ± 0.0016 | **0.8345 ± 0.0014** | **0.8332 ± 0.0015** | **0.8266 ± 0.0031** |
| 50 Hz 工频耦合 | CardioDistill-1L | **0.8357 ± 0.0005** | **0.8355 ± 0.0010** | 0.8341 ± 0.0037 | 0.8280 ± 0.0115 | 0.8174 ± 0.0172 |
| 多源复合干扰 | Student-1L-Base | 0.8347 ± 0.0017 | 0.8348 ± 0.0021 | 0.8347 ± 0.0021 | 0.8340 ± 0.0018 | **0.8303 ± 0.0014** |
| 多源复合干扰 | **CardioDistill-1L** | **0.8357 ± 0.0005** | **0.8362 ± 0.0008** | **0.8364 ± 0.0015** | **0.8352 ± 0.0028** | 0.8291 ± 0.0055 |

![图 4-4 四类可穿戴生理噪声不同信噪比下的鲁棒性退化曲线图](figures/fig5_noise_robustness.png)

表 4-3 与图 4-4 呈现出明显的频段分化。在低频呼吸基线漂移的全部信噪比（20 dB 到 5 dB）以及中低强度的多源复合干扰（20、15、10 dB）下，CardioDistill-1L 每一档都略高于基线；10 dB 多源复合噪声下仍为 0.8352，比纯净波形只低 0.0005。

在 5 dB 强高频干扰下，结果相反：5 dB 肌电突发下 CardioDistill-1L 跌至 0.8249 ± 0.0056（基线为 0.8272 ± 0.0010），5 dB 近奈奎斯特 50 Hz 耦合下更是跌至 0.8174 ± 0.0172（基线为 0.8266 ± 0.0031），且种子间方差明显放大。本文认为可能的原因是：蒸馏全程在洁净的临床波形上进行，学生为了逼近 12 导联教师的隐层表征，更依赖细微的高频形态线索（例如 QRS 切迹与早期复极转折）。训练中没有见过带噪样本，这类特征在接近采样极限的 50 Hz 混叠干扰下最先受损。这一解释尚未经过专门实验验证。若要面向强运动伪影场景部署，可在训练期让洁净输入的教师指导带噪输入的学生，即参考 Noisy Student[14]思路的带噪一致性蒸馏。

推理速度与导出一致性汇总见表 4-4。在纯 CPU、Batch = 1 条件下连续运行 200 次测得：12 导联教师平均耗时 11.17 ms，单导联学生参数量减少 74.98% 后平均耗时降到 5.48 ms（提速 2.04 倍）。导出为 2,914.4 KB（约 2.85 MB）的自包含 ONNX 文件后，Python ONNX Runtime 与 PyTorch 原生前向输出的 logits 最大绝对误差控制在 $10^{-6}$ 量级以下，闭式 1D Grad-CAM++ 最大误差为 $3.53 \times 10^{-5}$。在浏览器离线 WebAssembly 环境下，加载精简单 WASM 文件（14.16 MB）完成单条 10 秒心电推理和五类归因的实测耗时为 17.2–20.9 ms；独立命令行工具 `cardiodistill predict` 含模型冷加载的端到端耗时约 290.05 ms。

**表 4-4 模型推理效率、ONNX 导出数值一致性与跨端运行延迟实测**

| 运行时 / 产物形态 | 模型或运行库体积 | Logits 最大绝对误差 | 解析型 Grad-CAM++ 最大误差 | 实测单条延迟 |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch CPU（Teacher-12L） | 2,967,685 参数 | 基准参考 | — | 11.17 ms |
| PyTorch CPU（CardioDistill-1L） | 742,405 参数 | 基准参考 | 基准参考 | 5.48 ms |
| `student_1l_cardiodistill.onnx`（ORT CPU） | 2,914.4 KB | $7.15 \times 10^{-7}$ | $3.53 \times 10^{-5}$ | CLI 含加载 290.05 ms |
| `student_1l_baseline.onnx`（ORT CPU） | 2,914.4 KB | $3.58 \times 10^{-7}$ | — | 与 PyTorch 数值对齐 |
| 浏览器离线 `onnxruntime-web/wasm` | 2.85 MB ONNX + 14.16 MB WASM | 与本地 ONNX 一致 | 无自动求导闭式实时计算 | 17.2–20.9 ms |

### 4.5 1D Grad-CAM++ 波形时间区间归因分析

![图 4-5 典型异常心电病例 Lead I 波形与 1D Grad-CAM++ 异常区间归因图](figures/fig6_waveform_attribution.png)

图 4-5 抽取了 Fold 10 测试集中的典型异常病例，将 Lead I 原始波形与 1D Grad-CAM++ 热力权重叠加显示。在 MI 与 STTC 病例上，高权重区间主要落在 QRS 终末段、J 点偏移及紧随其后的 ST-T 复极段；在 CD 病例上，焦点则收束到增宽畸形的 QRS 主波区域。对比同类个案的预测概率还可以看到，在部分单导联基线给出偏低置信度的病例上，CardioDistill-1L 的输出更贴近 12 导联教师的判断参考。热力归因不能替代电生理机制解释，但可以帮助使用者快速识别模型被基线漂移或尖刺伪影误导的情况。

## 5 可交互心电辅助筛查系统与本地离线工程实现

![图 5-1 CardioDistill 交互式心电辅助筛查工作台实机运行截图](figures/fig7_workbench_ui.png)

为了让模型、归因和噪声评测都能脱离静态图表直接上手检验，本文基于 FastAPI 后端与 React + TypeScript + Vite 前端构建了交互式辅助筛查工作台（见图 5-1），并在更新版本中补齐了浏览器本地离线推理、真实穿戴设备波形导入与独立命令行工具。

工作台围绕三个功能视图组织：
- **实时监护视图**：内置 12 例匿名 Fold 10 测试病例，支持在单导联 Lead I 与 12 导联全景之间切换。画布实时渲染波形、R 峰标记与双色 1D Grad-CAM++ 时间热力柱，侧栏同步显示推理耗时、BPM、平均 RR 间期、SDNN 与五类概率，并支持导出附带非临床声明的筛查报告。
- **跨导联蒸馏解剖视图**：以 12 路导联到 0.74M 学生节点的连线权重展示空间汇聚关系，点击五类异常中的任意一项，系统即时重算对应类别的 1D Grad-CAM++ 热力分布与师生概率雷达对比。
- **噪声压力实验室**：支持实时切换四类 ±0.2 dB 校准伪影及不同信噪比档位，在同一坐标系中叠绘纯净参考波形与加噪畸变波形，用残差阴影标出畸变幅度，并并排比较基线学生与 CardioDistill-1L 的概率保持率。

相比早期仅依赖本地 Python 后端的版本，当前系统在部署形态上做了三项关键改动。第一，支持 **FastAPI PyTorch 后端与浏览器离线 ONNX 双引擎切换**：前端 `frontend/dist/` 已打包约 2.85 MB 的自包含 ONNX 权重与 14.16 MB 精简 WebAssembly 运行时，哪怕只用静态文件服务器托管或完全断网，也能在本地浏览器以 17.2–20.9 ms 完成推理与闭式 Grad-CAM++ 计算，心电波形不经过任何外部网络。第二，新增 **Apple Watch 与多格式心电导入器**。消费级智能手表已在大规模人群研究中用于房颤筛查[15]，因此本文优先支持其导出格式：浏览器端可直接拖拽解析 Apple Health 导出的 512 Hz 单导联 CSV（兼容中英文元数据头、µV 单位及欧洲逗号小数），以及通用的单列或双列 CSV、TSV、TXT、JSON 文件，Python 后端与命令行另支持 WFDB 记录；对 30 秒等长记录提供 10 秒滑窗截取，采样率高于 110 Hz 时先执行边界保真均值滤波抗混叠，再线性重采样至 100 Hz / 1000 点送入模型。第三，提供独立命令行工具 `cardiodistill predict`（默认优先调用 ONNX 引擎，支持 `--engine onnx|torch`、`--start-sec` 滑窗起点与 `--json` 结构化输出），方便批处理或无界面环境下快速复核。

在复现门槛上，仓库直接附带 12 例匿名测试病例（`demo_assets/cases.json`）、30 秒 512 Hz Apple Watch 示例波形、标准 `.pt` / `.onnx` 权重及预构建的前端静态产物，克隆后无需下载 1.8 GB 的 PTB-XL 数据集，也不必预先安装 Node.js。核心模块、后端接口、ONNX 数值对齐、解析型 Grad-CAM++ 误差、Apple Health 波形解析及 CLI 输出均已覆盖在 25 项 Pytest 自动化测试中，并接入 GitHub Actions 持续集成校验。完整代码与使用说明见公开仓库 https://github.com/qqp666/CardioDistill 。

## 6 局限性与使用边界

系统可以在浏览器中直接运行，因此更需要说明它的使用边界。

第一，输出性质与非临床定位。模型给出的概率只是对 PTB-XL 静态队列统计分布的拟合，体位改变、电解质紊乱、合并用药或少见心电伪差都可能左右结果。无论网页界面、导出报告还是命令行终端，都显式标注“仅用于教学科研演示，不作临床诊断依据”。它不能替代心内科医师结合病史、心肌酶学与完整 12 导联心电图作出的医疗判断。

第二，队列与采集硬件的域偏移。PTB-XL 采集自欧洲医疗中心的临床静息设备[1]，电极接触稳定、采样率规范；而日常腕表干电极在皮肤阻抗、运动伪影及人群分布上与之存在明显差异。当前系统虽已打通 Apple Watch CSV 的解析与推理链路，但缺少独立外部临床队列（如 CPSC2018[16]或真实多中心穿戴随访数据）的跨中心验证，尚不能对外宣称真实穿戴场景下的临床敏感度。

第三，采样率限制与高频噪声短板。100 Hz 采样率把 50 Hz 工频刚好卡在奈奎斯特边界上，导致无法在输入端用常规数字陷波器干净滤除，这也是表 4-3 中 5 dB 工频干扰下蒸馏模型退化更快的客观背景。真实 250–512 Hz 穿戴硬件在降采样前完全可以先做硬件或数字陷波滤波，再配合带噪一致性蒸馏训练，有望补齐这一短板。

第四，概率校准与单导联信息天花板。响应蒸馏带来了 ECE 上升（0.0427 对 0.0220），部署前应补充验证集温度后校准。更根本的是，Lead I 单通道本身看不见与之正交的空间电位分量，知识蒸馏能更充分地利用已有形态线索、降低训练方差，却无法突破这一信息限制。如果硬件形态允许，直接采 I+II 双导联比继续深挖单导联蒸馏收益大得多。

## 7 结论

本文面向可穿戴单导联心电筛查的精度落差、可解释性与本地隐私部署需求，实现了置信度门控双层跨导联知识蒸馏框架 CardioDistill 及其双端推理工作台。在严格零患者重叠的 PTB-XL v1.0.3 基准上，将 12 导联教师（2.97M 参数）迁移至单导联学生（0.74M 参数，缩减 74.98%）后，推理阶段不引入任何额外开销（CPU 单条 5.48 ms，提速 2.04 倍），CardioDistill-1L 取得单导联最高 Macro-F1（0.6172）与 STTC AUROC（0.8803），并将三随机种子 Macro-AUROC 标准差压低 70.6%（±0.0005）。单种子消融显示置信门控对判别指标有小幅正向作用，仍需多种子实验确认；导联对比则表明，从单导联扩展至 I+II 双导联可将 Macro-AUROC 提高到 0.8852 以上。工程侧，本文通过闭式解析型 1D Grad-CAM++（与 PyTorch 最大误差 $3.53 \times 10^{-5}$）和约 2.85 MB 的自包含 ONNX 导出，打通了浏览器 WebAssembly 17.2–20.9 ms 本地离线推理、Apple Watch 512 Hz CSV 滑窗导入与 CLI 调用。后续工作将重点针对本次实测暴露的两项不足展开：通过验证集温度缩放修复软蒸馏引入的校准误差，并引入带噪一致性蒸馏与外部跨中心队列验证。

## 致谢

感谢《医学人工智能导论》任课教师胡桓老师在课程讲授与实践选题上的指导，使本项工作得以从单一算法实验推进到可复现的端侧系统。同时感谢 PhysioNet 与 PTB-XL 数据集维护团队，以及 PyTorch、ONNX Runtime 和开源前端社区提供的基础工具支持。

AI 工具使用说明：按照课程要求，本文在项目开发与论文撰写过程中使用了 AI 辅助工具，用于代码编写、文字润色和排版脚本生成。文中全部实验数据来自仓库 experiments/results 目录下的实测输出，作者对论文与项目内容的真实性、准确性和完整性负责。

---

## 参考文献

[1] WAGNER P, STRODTHOFF N, BOUSSELJOT R-D, et al. PTB-XL, a large publicly available electrocardiography dataset[J]. Scientific Data, 2020, 7(1): 154. DOI: 10.1038/s41597-020-0495-6.

[2] STRODTHOFF N, WAGNER P, SCHAEFFTER T, et al. Deep learning for ECG analysis: Benchmarks and insights from PTB-XL[J]. IEEE Journal of Biomedical and Health Informatics, 2021, 25(5): 1519-1528. DOI: 10.1109/JBHI.2020.3022989.

[3] RIBEIRO A H, RIBEIRO M H, PAIXÃO G M M, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network[J]. Nature Communications, 2020, 11(1): 1760. DOI: 10.1038/s41467-020-15432-4.

[4] HANNUN A Y, RAJPURKAR P, HAGHPANAHI M, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network[J]. Nature Medicine, 2019, 25(1): 65-69. DOI: 10.1038/s41591-018-0268-3.

[5] HINTON G, VINYALS O, DEAN J. Distilling the knowledge in a neural network[EB/OL]. arXiv:1503.02531, 2015.

[6] ROMERO A, BALLAS N, KAHOU S E, et al. FitNets: Hints for thin deep nets[C]//Proceedings of the 3rd International Conference on Learning Representations (ICLR). San Diego: ICLR, 2015.

[7] HE K, ZHANG X, REN S, et al. Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). Las Vegas: IEEE, 2016. DOI: 10.1109/CVPR.2016.90.

[8] HU J, SHEN L, SUN G. Squeeze-and-excitation networks[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Salt Lake City: IEEE, 2018. DOI: 10.1109/CVPR.2018.00745.

[9] SELVARAJU R R, COGSWELL M, DAS A, et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization[C]//Proceedings of the IEEE International Conference on Computer Vision (ICCV). Venice: IEEE, 2017. DOI: 10.1109/ICCV.2017.74.

[10] CHATTOPADHAY A, SARKAR A, HOWLADER P, et al. Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks[C]//Proceedings of the 2018 IEEE Winter Conference on Applications of Computer Vision (WACV). Lake Tahoe: IEEE, 2018. DOI: 10.1109/WACV.2018.00097.

[11] PAN J, TOMPKINS W J. A real-time QRS detection algorithm[J]. IEEE Transactions on Biomedical Engineering, 1985, BME-32(3): 230-236. DOI: 10.1109/TBME.1985.325532.

[12] GUO C, PLEISS G, SUN Y, et al. On calibration of modern neural networks[C]//Proceedings of the 34th International Conference on Machine Learning (ICML). Sydney: PMLR, 2017.

[13] GOLDBERGER A L, AMARAL L A N, GLASS L, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals[J]. Circulation, 2000, 101(23): e215-e220. DOI: 10.1161/01.CIR.101.23.e215.

[14] XIE Q, LUONG M-T, HOVY E, et al. Self-training with noisy student improves ImageNet classification[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Seattle: IEEE, 2020: 10687-10698.

[15] PEREZ M V, MAHAFFEY K W, HEDLIN H, et al. Large-scale assessment of a smartwatch to identify atrial fibrillation[J]. The New England Journal of Medicine, 2019, 381(20): 1909-1917. DOI: 10.1056/NEJMoa1901183.

[16] LIU F, LIU C, ZHAO L, et al. An open access database for evaluating the algorithms of electrocardiogram rhythm and morphology abnormality detection[J]. Journal of Medical Imaging and Health Informatics, 2018, 8(7): 1368-1373. DOI: 10.1166/jmihi.2018.2442.
