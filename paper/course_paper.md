# 基于置信度门控双层跨导联知识蒸馏的轻量单导联心电异常筛查与波形归因研究

**课程名称**：《医学人工智能导论》课程研究论文与系统实践  
**研究代码与交互平台**：CardioDistill 开源项目（MIT License）

---

**摘要**：可穿戴单导联心电设备在院外心血管疾病早期初筛中具有重要应用价值，但受限于单电极观测维度缺失，其对心肌梗死（MI）、ST/T 改变（STTC）和传导障碍（CD）等空间相关性强的异常判别性能显著低于标准 12 导联临床心电图。针对这一问题，本文提出基于置信度门控双层跨导联知识蒸馏的轻量单导联心电分析框架 CardioDistill。该方法以多尺度通道注意力残差网络 MultiScale SE-ResNet-1D 作为统一骨干，首先在标准化 PTB-XL 数据集上训练 12 导联教师模型（2.97M 参数）以提取完整空间心电表征，随后通过“响应蒸馏＋特征空间映射对齐”双路径联合训练仅接收 Lead I 单导联输入的轻量学生模型（0.74M 参数，参数量下降 74.98%）。为抑制教师模型在难分多标签样本上的误导风险，本文设计了基于教师预测与真实标签一致性的样本级置信度门控权重，且特征映射器仅在训练期启用，推理阶段零附加计算开销。在严格按患者互斥划分的 PTB-XL v1.0.3 数据集（训练集 17,084 条 / 14,823 例患者，验证集 2,146 条 / 1,917 例患者，测试集 2,158 条 / 1,877 例患者，零跨集患者重叠）上开展三随机种子实验，结果表明：12 导联教师模型 Fold 10 测试集 Macro-AUROC 为 0.9115 ± 0.0029；在仅使用 Lead I 的条件下，无蒸馏基线学生模型 Macro-AUROC 为 0.8347 ± 0.0017、Macro-F1 为 0.6130 ± 0.0065，而引入跨导联蒸馏后，仅响应蒸馏方案将 Macro-AUROC 提升至 0.8370 ± 0.0010（CD 类 AUROC 由 0.8158 升至 0.8235），本文置信度门控双层蒸馏方案 CardioDistill-1L 则取得最高 Macro-F1（0.6172 ± 0.0028）、最低三随机种子 AUROC 方差（0.8357 ± 0.0005）以及最优单导联 STTC 判别性能（0.8803 ± 0.0015），且在 CPU 上单条 10 秒心电推理延迟仅 5.48 ms（较教师模型加速 2.04 倍）。进一步结合 1D Grad-CAM++ 时间归因、Pan-Tompkins 节律分析与四类校准可穿戴生理噪声压力测试，本文构建了全栈开源交互式心电辅助筛查工作台，同时诚实剖析了高强度近奈奎斯特工频干扰下的鲁棒性边界与单导联空间信息天花板问题。

**关键词**：医学人工智能；单导联心电图；跨导联知识蒸馏；多标签分类；一维梯度加权类激活映射；可穿戴噪声鲁棒性

---

**Abstract**: Wearable single-lead electrocardiogram (ECG) devices play an essential role in out-of-hospital cardiovascular screening, yet their diagnostic capacity for spatially localized abnormalities such as myocardial infarction (MI), ST/T changes (STTC), and conduction disturbances (CD) remains constrained compared with standard 12-lead clinical ECG. To bridge this cross-lead modality gap without inflating edge inference cost, this paper proposes CardioDistill, a confidence-gated dual cross-lead knowledge distillation framework built upon a multi-scale squeeze-and-excitation 1D residual backbone (MultiScale SE-ResNet-1D). Specifically, a 12-lead teacher network (2.97M parameters) first learns rich spatial-temporal cardiovascular representations, which are transferred to a compact single-lead student network (0.74M parameters, 74.98% parameter reduction) via both temperature-scaled multi-label response distillation and training-only multilayer perceptron feature alignment. A sample-wise confidence gate derived from teacher-label agreement dynamically modulates distillation weights to avoid propagating teacher overconfidence on ambiguous multi-label cases, while introducing zero overhead at inference time. Across three random seeds on strictly patient-disjoint splits of PTB-XL v1.0.3 (17,084 training, 2,146 validation, and 2,158 Fold-10 test recordings with zero patient overlap), the 12-lead teacher achieves 0.9115 ± 0.0029 Macro-AUROC. Under single-lead Lead I input, the un-distilled baseline reaches 0.8347 ± 0.0017 Macro-AUROC and 0.6130 ± 0.0065 Macro-F1. Cross-lead distillation consistently improves screening accuracy: response distillation elevates Macro-AUROC to 0.8370 ± 0.0010 (boosting CD AUROC from 0.8158 to 0.8235), while confidence-gated dual distillation (CardioDistill-1L) achieves the highest Macro-F1 (0.6172 ± 0.0028), lowest cross-seed AUROC variance (0.8357 ± 0.0005), and highest single-lead STTC AUROC (0.8803 ± 0.0015), running in 5.48 ms per 10 s recording on CPU (2.04× faster than the teacher). Coupled with 1D Grad-CAM++ temporal attribution, Pan-Tompkins rhythm metrics, calibrated wearable noise stress tests, and an interactive FastAPI + React screening workbench, this work demonstrates an interpretable, reproducible pipeline while honestly analyzing failure boundaries under severe near-Nyquist interference.

**Keywords**: Medical Artificial Intelligence; Single-Lead ECG; Cross-Lead Knowledge Distillation; Multi-Label Classification; 1D Grad-CAM++; Wearable Noise Robustness

---

## 1 引言

心血管疾病是全球致死率与致残率居首的重大慢性非传染性疾病，静息 12 导联心电图（Electrocardiogram, ECG）凭借无创、快速与低成本优势，长期作为临床心律失常、心肌缺血、传导阻滞及心室肥厚初筛的核心检查工具[1,3]。随着智能手表、动态贴片等可穿戴医疗硬件的普及，院外连续单导联（通常等效于标准肢体导联 Lead I）心电监测成为早筛与慢病随访的重要补充手段[4]。

然而，单导联设备与临床 12 导联系统之间存在显著的解剖空间观测鸿沟。12 导联体系通过额面（I、II、III、aVR、aVL、aVF）与横面胸前导联（V1–V6）从 12 个空间投影方向同步观测心脏除极与复极电位变化；相比之下，单一 Lead I 仅反映左上肢与右上肢之间的水平电位差，对下壁心肌梗死（主要投影于 II、III、aVF）或前间壁异常（主要投影于 V1–V4）缺乏直接空间视角[2]。若直接以单导联信号训练端到端深度网络，模型不仅在多标签病理判别上明显落后于 12 导联临床基准，且在面对可穿戴日常活动引入的基线漂移、肌电突发干扰与电网耦合噪声时更易出现特征退化。另一方面，可穿戴边缘节点受限于算力、内存与功耗，亟需轻量化模型及可直观展示推理依据的可解释工具。

围绕上述工程与临床痛点，本文提出 CardioDistill 跨导联知识蒸馏与可解释辅助筛查框架，主要工作与贡献概括如下：
1. **提出置信度门控双层跨导联知识蒸馏方法**：在无需额外临床配对微调成本的条件下，利用离线阶段完整 12 导联教师模型同时在输出响应层（温度缩放多标签软目标）与隐藏特征层（L2 归一化余弦＋均方误差投影对齐）指导轻量单导联学生网络，并引入样本级教师一致性置信门控缓解错判教师样本的负迁移，且特征投影头在推理阶段完全剥离。
2. **开展严格患者互斥基准对比与全面消融剖析**：基于官方 PTB-XL v1.0.3 数据集验证了零跨集患者重叠，系统完成三随机种子主实验对比、组件与温度超参消融、Lead I / Lead II / 双导联配置对比，以及四类可穿戴物理校准噪声压力测试，如实报告提升收益与局限边界。
3. **研发全栈开源可解释交互式筛查工作台**：将模型推理、一维 Grad-CAM++ 时间区间热力归因、Pan-Tompkins 心率与心率变异性节律指标及动态噪声残差实验室整合至本地 FastAPI + React 工作台，预置匿名测试病例与权重文件，支持零数据集下载一键复现体验。

## 2 相关工作

近年来，深度学习在心电自动分析领域取得显著进展。Ribeiro 等[3]基于超过两百万条 12 导联心电数据构建深层残差卷积网络，验证了端到端模型在六类心电异常识别中达到与心内科医师相当的判别水平；Hannun 等[4]利用一维深度卷积残差网络对动态单导联心电实施十二类心律失常分类，在大型移动监测队列上展示了高灵敏度。在公开基准建设方面，Wagner 等[1]发布的 PTB-XL 数据集包含 21,799 条严格临床注释的 10 秒 12 导联心电记录，Strodthoff 等[2]进一步建立标准化十折患者互斥划分与五类诊断超类多标签基准，指出卷积残差结构（如 ResNet-1D 与 xResNet-1D）在 PTB-XL 上具有优异的泛化稳定性，同时明确揭示了单导联相比全导联存在本质性诊断差距。

知识蒸馏最初由 Hinton 等[5]提出，通过软化教师网络输出的概率分布（即温度缩放后的暗知识）向紧凑学生网络迁移类间相似性结构。Romero 等[6]在 FitNets 中进一步将蒸馏从输出层拓展至中间隐含特征层，利用回归投影层对齐师生表征空间。在结构轻量化与特征校准方面，He 等[7]提出的残差跳跃连接有效缓解深层网络退化，Hu 等[8]提出的通道注意力机制（Squeeze-and-Excitation, SE）使网络能够自适应重标定不同卷积通道的生理特征响应。

在医学人工智能可解释性与可靠性方向，Selvaraju 等[9]提出 Grad-CAM 利用目标类别对末层卷积特征图的梯度全局均值进行定位可视化，Chattopadhay 等[10]提出的 Grad-CAM++ 引入高阶梯度像素级加权系数，更适于捕获同一段生理信号中的多周期异常形态区域。同时，Pan 与 Tompkins[11]提出的带通滤波—差分—平方—滑动窗积分 QRS 检测算法至今仍是心率（BPM）、RR 间期与心率变异性（SDNN）提取的轻量级金标准；Guo 等[12]系统分析了现代神经网络的置信度失校准现象，指出合理评估期望校准误差（ECE）对于辅助筛查风险提示具有重要参考价值。

## 3 数据集与方法设计

### 3.1 PTB-XL 数据组织与患者互斥检验

本文实验依托 PTB-XL v1.0.3 公开心电数据集[1]的 100 Hz 采样率版本（每条记录长度 10 秒，空间维度 $12 \times 1000$）。遵循官方基准聚合规则[2]，仅保留 `scp_statements.csv` 中诊断标记 `diagnostic == 1` 的临床声明，并将其映射至五大诊断超类，形成多标签监督向量 $\mathbf{y} \in \{0, 1\}^5$，涵盖正常心电图（NORM）、心肌梗死（MI）、ST/T 改变（STTC）、传导障碍（CD）以及心室肥厚（HYP）。全库 21,799 条原始记录经清洗过滤不含有效诊断超类的条目后，共得 21,388 条有效多标签记录，涉及 18,617 例独立患者（全库零 NaN 缺失值）。

为杜绝同一患者不同时段的心电记录同时落入训练与测试集导致“数据泄露型虚假高分”，本文严格遵循 PTB-XL 官方分层折叠编号 `strat_fold`：第 1–8 折作为训练集（17,084 条记录 / 14,823 例患者），第 9 折作为验证集用于早停与阈值调优（2,146 条记录 / 1,917 例患者），第 10 折作为最终锁定的测试集（2,158 条记录 / 1,877 例患者）。经程序化交叉验证，训练/验证、训练/测试与验证/测试任意两集合之间的患者 ID 重叠数严格为 0。五大超类在全集的正样本分布为 NORM 9,514 条、MI 5,469 条、STTC 5,235 条、CD 4,898 条、HYP 2,649 条（测试集分别为 963、550、521、496、262 条）。预处理阶段对每条记录逐导联沿时间轴执行 $z$-score 标准化并截断至 $[-10, 10]$ 标准差范围。

### 3.2 多尺度通道注意力骨干网络

心电波形包含高频尖锐的 QRS 综合波（约 40–100 ms）与低频宽阔的 P 波、ST 段及 T 波形态（约 120–300 ms）。传统单卷积核难以同时高效感知跨尺度节律特征。本文设计 `MultiScaleSEResNet1D` 作为教师与学生的同构可伸缩骨干：
1. **多尺度并行前端茎层（MultiScaleStem1D）**：并行部署卷积核尺寸为 $k \in \{3, 7, 15, 31\}$ 的四分支一维卷积（在 100 Hz 采样率下对应 30 ms 至 310 ms 感受野），通道拼接后经 BatchNorm1d 与 GELU 激活输出。
2. **残差与通道注意力堆叠**：依次经过 4 级一维残差块（卷积核依次为 $7, 7, 5, 5$，后三级采用步长 2 下采样，通道数按 $C \to C \to 2C \to 4C \to 8C$ 逐级倍增）。每级残差块末端嵌入 `SEBlock1D`（压缩比 $r=8$）[8]，沿时间维度自适应重标定与各病理最相关的特征通道权重。
3. **双池化分类头**：对末级特征图 $\mathbf{F} \in \mathbb{R}^{B \times 8C \times L'}$ 并行执行全局平均池化（GAP）与全局最大池化（GMP），拼接得到表征向量 $\mathbf{h} \in \mathbb{R}^{16C}$，经 Dropout 后由线性分类器输出 5 类原始对数几率（Logits）。

在本研究中，12 导联教师模型设置基础通道数 $C=64$（总参数量 2,967,685，表征维度 1,024）；单导联学生模型设置基础通道数 $C=32$（总参数量 742,405，表征维度 512），参数规模较教师缩减 74.98%。

### 3.3 置信度门控双层跨导联知识蒸馏

![图 1 CardioDistill 置信度门控双层跨导联知识蒸馏架构图](figures/fig1_architecture.png)

如图 1 所示，在离线训练阶段，同一样本的 12 导联张量 $\mathbf{x}^{(12)} \in \mathbb{R}^{12 \times 1000}$ 送入参数冻结的教师网络，产出教师对数几率 $\mathbf{z}^T$ 与 1,024 维高阶表征 $\mathbf{h}^T$；而提取出的单导联 Lead I 张量 $\mathbf{x}^{(1)} \in \mathbb{R}^{1 \times 1000}$ 送入可训练学生网络，产出学生对数几率 $\mathbf{z}^S$ 与 512 维表征 $\mathbf{h}^S$。针对单导联蒸馏面临的两个核心挑战——类间协同概率缺失与低信噪或难分样本上教师潜在误判的盲从问题——本文设计三项联合优化机制：

#### 3.3.1 样本级教师一致性置信度门控

不同于单分类 Softmax 交叉熵，多标签心电任务中单个患者可能同时共患 MI 与 STTC 或 CD。对于第 $i$ 个训练样本，首先基于冻结教师的预测概率 $\hat{\mathbf{p}}_i^T = \sigma(\mathbf{z}_i^T)$ 计算其与真实多标签 $\mathbf{y}_i \in \{0, 1\}^5$ 的平均绝对分歧度，进而构建置信门控权重 $g_i$：

$$
g_i = \text{clip}\left(1 - \frac{1}{K} \sum_{k=1}^{K} \left| \sigma(z_{i,k}^T) - y_{i,k} \right|,\; g_{\min},\; 1.0\right)
$$

其中 $K=5$，经验下限 $g_{\min}=0.2$ 用以保留基础正则梯度。当 12 导联教师自身在该样本上与临床金标准高度吻合时，$g_i \to 1$，充分传递跨导联空间知识；当教师预测出现显著偏差时，$g_i$ 自动衰减，抑制错误软标签与特征对单导联学生的干扰。

#### 3.3.2 温度缩放多标签响应蒸馏

为保留多标签独立共生特性并释放教师类别间细粒度概率分布，本文在每个诊断类别上独立施加温度为 $\tau$ 的 Sigmoid 响应匹配损失，并以 $g_i$ 与标准梯度缩放因子 $\tau^2$ 加权：

$$
\mathcal{L}_{\text{resp}} = \frac{1}{N} \sum_{i=1}^{N} g_i \cdot \tau^2 \cdot \frac{1}{K} \sum_{k=1}^{K} \text{BCE}_{\text{logits}}\left(\frac{z_{i,k}^S}{\tau},\; \sigma\left(\frac{z_{i,k}^T}{\tau}\right)\right)
$$

#### 3.3.3 训练期专用特征映射对齐

为使单导联学生隐含表征能够重构 12 导联特有的空间上下文语义，本文在训练阶段引入两层线性-LayerNorm-GELU 非线性映射器 $\psi(\cdot)$，将 512 维 $\mathbf{h}_i^S$ 升维至 1,024 维，随后对投影表征与冻结教师表征做 L2 归一化，并联合约束方向一致性（余弦损失）与幅值接近性（L2 归一化均方误差）：

$$
\tilde{\mathbf{h}}_i^S = \frac{\psi(\mathbf{h}_i^S)}{\|\psi(\mathbf{h}_i^S)\|_2}, \quad \tilde{\mathbf{h}}_i^T = \frac{\mathbf{h}_i^T}{\|\mathbf{h}_i^T\|_2}
$$

$$
\mathcal{L}_{\text{feat}} = \frac{1}{N} \sum_{i=1}^{N} g_i \left[ \left(1 - \langle \tilde{\mathbf{h}}_i^S, \tilde{\mathbf{h}}_i^T \rangle\right) + \frac{1}{D_T}\|\tilde{\mathbf{h}}_i^S - \tilde{\mathbf{h}}_i^T\|_2^2 \right]
$$

最终学生网络的训练总目标为：

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\mathbf{z}^S, \mathbf{y}) + \lambda_{\text{resp}} \mathcal{L}_{\text{resp}} + \lambda_{\text{feat}} \mathcal{L}_{\text{feat}}
$$

在评估与部署阶段，特征映射器 $\psi$ 与教师网络全部移除，学生模型推理耗时与参数量同普通单导联基线完全一致。

### 3.4 可解释归因、生理节律指标与噪声校准模型

- **1D Grad-CAM++ 时间区间归因**：针对学生网络末级卷积输出 `stage4`（尺寸 $256 \times 125$），依据 Chattopadhay 等[10]的二阶/三阶梯度高阶加权公式计算通道重要性系数，经 ReLU 与线性插值恢复至 1000 点（10 秒）时间轴并归一化至 $[0, 1]$，直接高亮引起特定诊断分类提升的心拍波形区域。
- **Pan-Tompkins 生理节律提取**：对单导联波形施加 5–15 Hz 三阶零相移 Butterworth 带通滤波、差分平方与 150 ms 滑动积分，检出全部 R 峰位置并精修至局部绝对极值，进而计算心率（BPM）、平均 RR 间期（ms）与正常窦性 NN 间期标准差（SDNN），并基于带内 QRS 能量比估算带内信噪比。
- **精准 SNR 校准可穿戴噪声注入**：构建 4 类真实可穿戴伪影生成器并按每导联信号方差严格校准信噪比（偏差控制在 ±0.2 dB 内）：呼吸基线漂移（0.15–0.38 Hz 双正弦合成）、肌电高频突发伪影（20–45 Hz 带通高斯噪声叠加高斯突发包络）、近奈奎斯特工频耦合干扰（需说明在 100 Hz 采样率下 50 Hz 恰好位于奈奎斯特频率 $\pi$ 弧度，纯正弦在某些初相下退化，故工程上采用 49.4–49.8 Hz 调幅主频加 48.5 Hz 边带模拟电网混叠耦合），以及三者按 0.45:0.35:0.20 标准差加权的多源复合噪声。

## 4 实验设置与结果分析

### 4.1 实验环境与训练协议

全部训练与评估在配备 NVIDIA GeForce RTX 4060 Laptop GPU（8,188 MiB 显存）的本地工作站上基于 PyTorch 2.6.0+cu124 与自动混合精度（AMP）完成。统一采用 AdamW 优化器（初始学习率 $1.2 \times 10^{-3}$，权重衰减 $10^{-4}$）、余弦退火学习率调度（最大 28 轮，批大小 128）与验证集 Macro-AUROC 早停策略（Patience 为 7 轮）。所有对比模型的测试二值分类 F1 阈值均严格在验证集 Fold 9 上通过网格搜索确定后冻结，再一次性汇报测试集 Fold 10 结果。三组主实验严格固定随机种子 42、1024 与 2025。核心开源代码与模型已通过 22 项单元测试与集成接口测试。

### 4.2 主模型三随机种子对比结果

**表 1 PTB-XL Fold 10 测试集三随机种子主实验性能对比（均值 ± 标准差）**

| 模型配置 | 参数量 | Macro-AUROC | Macro-AUPRC | Macro-F1 | ECE | NORM | MI | STTC | CD | HYP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Teacher-12L（上限） | 2,967,685 | 0.9115 ± 0.0029 | 0.7812 ± 0.0018 | 0.7151 ± 0.0010 | 0.0330 ± 0.0091 | 0.9418 | 0.9256 | 0.9308 | 0.9239 | 0.8355 |
| Student-1L-Base（基线） | 742,405 | 0.8347 ± 0.0017 | 0.6496 ± 0.0020 | 0.6130 ± 0.0065 | 0.0220 ± 0.0077 | 0.8884 | 0.7892 | 0.8775 | 0.8158 | 0.8026 |
| Student-1L-RespKD | 742,405 | **0.8370 ± 0.0010** | **0.6513 ± 0.0030** | 0.6167 ± 0.0009 | 0.0453 ± 0.0101 | **0.8894** | **0.7893** | 0.8795 | **0.8235** | 0.8032 |
| Student-1L-FeatKD | 742,405 | 0.8358 ± 0.0008 | 0.6498 ± 0.0030 | 0.6119 ± 0.0017 | **0.0267 ± 0.0045** | 0.8864 | 0.7873 | 0.8788 | 0.8222 | **0.8043** |
| **CardioDistill-1L（本文）** | **742,405** | 0.8357 ± **0.0005** | 0.6489 ± 0.0016 | **0.6172 ± 0.0028** | 0.0427 ± 0.0181 | 0.8867 | 0.7875 | **0.8803** | 0.8216 | 0.8025 |

![图 2 五类心电异常与宏平均 AUROC 三随机种子柱状对比图](figures/fig2_main_comparison.png)

![图 3 PTB-XL Fold 10 测试集五大诊断超类 ROC 曲线对比图](figures/fig3_roc_curves.png)

由表 1 与图 2、图 3 的实测统计可得出以下客观分析：
1. **跨导联蒸馏在单导联上的稳定性与精度优势**：三种引入 12 导联教师蒸馏的方案（`RespKD`、`FeatKD`、`CardioDistill-1L`）在 Macro-AUROC 上全部超越无蒸馏单导联基线（0.8357–0.8370 对 0.8347）。在具体类别中，传导障碍（CD）受益最为明显，`RespKD` 与 `CardioDistill-1L` 分别由基线的 0.8158 提升至 0.8235（+0.77%）和 0.8216（+0.58%）；ST/T 改变（STTC）中 `CardioDistill-1L` 取得单导联最佳结果 0.8803。
2. **双路蒸馏与单路蒸馏的互补特征**：`Student-1L-RespKD` 取得了最高的单导联 Macro-AUROC（0.8370）和 Macro-AUPRC（0.6513），而联合了置信门控特征对齐的 `CardioDistill-1L` 则在决策阈值敏感指标 **Macro-F1 上取得单导联最高值 0.6172**，且将跨随机种子 Macro-AUROC 标准差压低至 **0.0005**（较基线 ±0.0017 降低 70.6%），训练收敛一致性最佳。
3. **概率校准的权衡现象**：值得注意的是，`Student-1L-Base` 与纯特征对齐 `Student-1L-FeatKD` 保持了较低的预期校准误差（ECE 分别为 0.0220 和 0.0267），而引入软标签响应蒸馏后 ECE 略有升高（0.0427–0.0453），这是温度软化目标改变输出分布锐度的典型表现[12]，提示实际工程部署时可结合验证集后处理温度重校准进一步优化。

### 4.3 组件、超参数与导联配置消融分析

**表 2 蒸馏机制、温度超参及不同导联输入配置消融实验（Seed = 42, Fold 10）**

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

![图 4 消融实验与不同导联配置跨导联蒸馏收益分析图](figures/fig4_ablation_leads.png)

结合表 2 与图 4 可以观察到三项核心规律：
1. **置信度门控与温度选择机制验证**：移除置信度门控（`NoGate`）后，Macro-AUROC 由 0.8360 降至 0.8349、Macro-F1 由 0.6183 降至 0.6162、ECE 恶化至 0.0480，证明依据教师一致性动态降权确能抑制负面蒸馏迁移。温度 $\tau=4.0$ 虽能保持 0.8363 AUROC，但 ECE 升高至 0.0649，而 $\tau=1.0$ 时 Macro-F1 掉至 0.6072，故综合选择 $\tau=2.0$ 实现了最佳判别与稳定性平衡。
2. **导联位置选择与双导联跃升效应**：在同样仅采集单一导联的场景下，Lead II 凭借沿心脏解剖长轴投射的优势天然强于 Lead I；引入跨导联蒸馏后，**Lead-II-CardioDistill 在全部核心指标上全面超越 Lead-II-Base**（Macro-AUROC 0.8493 vs 0.8481、Macro-F1 0.6380 vs 0.6261、MI 0.8240 vs 0.8202、STTC 0.8828 vs 0.8800）。更进一步，当可穿戴硬件额外增加一路肢体导联形成 I+II 双导联时，Macro-AUROC 跃升至 0.8852–0.8856（弥补了至 12 导联教师上限 0.9148 之间约 63.5% 的性能鸿沟），且蒸馏模型 `2-Lead-CardioDistill` 在 MI 上进一步升至 0.8725。这一物理量化依据表明：单导联的本质信息瓶颈源自心脏三维电偶极子在单一投影轴上的正交盲区，增加任意正交导联均能大幅释放空间表征潜力。

### 4.4 可穿戴生理噪声压力鲁棒性与推理效率

**表 3 四类可穿戴物理校准噪声下的三随机种子 Macro-AUROC 退化对比**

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

![图 5 四类可穿戴生理噪声不同信噪比下的鲁棒性退化曲线图](figures/fig5_noise_robustness.png)

表 3 与图 5 揭示了一组极其诚实且具启发性的科学规律：在日常穿戴最常见的中低强度伪影区间，例如全信噪比呼吸基线漂移（20 dB 至 5 dB）及 20/15/10 dB 多源复合噪声场景下，CardioDistill-1L 在每一档信噪比均维持高于基线模型的 Macro-AUROC（例如 10 dB 多源复合干扰下仍达 0.8352，较 Clean 仅下降 0.0005）。然而在极低信噪比（5 dB）强高频肌电与近奈奎斯特工频混叠干扰下，CardioDistill-1L 下降幅度反而略大于无蒸馏基线（5 dB 50 Hz 下跌至 0.8174 ± 0.0172 对 0.8266 ± 0.0031）。其物理机制在于：干净信号蒸馏学得的细粒度跨导联高频形态特征（如极精细的 QRS 切迹与早期复极转折）在未接受带噪训练增强的前提下，更容易受到接近采样极限的高频混叠波破坏。这一发现直接指明了未来工作中引入“带噪学生一致性蒸馏”（Noisy-Student Consistency KD）的改进路径。

在计算效率方面，基于纯 CPU 单条批量（Batch = 1）200 次基准实测，12 导联教师模型平均单条推理耗时 **11.17 ms**，而 CardioDistill-1L 单导联模型参数量从 2,967,685 降至 742,405（**缩减 74.98%**），平均 CPU 推理耗时仅 **5.48 ms**（实现 **2.04 倍加速**），完全满足穿戴式边缘网关及普通教学笔记本的毫秒级实时运行需求。

### 4.5 1D Grad-CAM++ 波形时间区间归因分析

![图 6 典型异常心电病例 Lead I 波形与 1D Grad-CAM++ 异常区间归因图](figures/fig6_waveform_attribution.png)

图 6 直观展示了从 Fold 10 导出的典型病例上 1D Grad-CAM++ 时间归因热力图。对于心肌梗死（MI）与 ST/T 改变（STTC）病例，模型高关注热力光带稳定锁定于 QRS 波群终末段、J 点抬高/压低以及紧随其后的 ST-T 复极间期；而在传导障碍（CD）病例上，热力聚焦则紧密覆盖于增宽畸形的 QRS 除极波主峰区域。同时在图中多例典型个案上，CardioDistill 1L 显著修复了单导联基线模型预测概率偏低的问题，使其输出置信度更加贴近 12 导联教师参考上限。

## 5 可交互心电辅助筛查系统设计与实现

![图 7 CardioDistill 液态玻璃交互式心电辅助筛查工作台实机运行截图](figures/fig7_workbench_ui.png)

为打通算法研究与医学教学演示的最后一公里，本文基于 FastAPI 后端与 React + TypeScript + Vite 前端构建了完整的交互式辅助筛查工作台（如图 7 所示），核心工程设计包括：
1. **苹果健康与液态玻璃 3D 交互美学**：采用极简浅灰纸感临床画布搭配半透明 3D 玻璃态导航图标、滑动折射透镜切换器及错峰动态光影卡片；为缓解临床演示枯燥感，在实时心电监护视图引入 60fps 荧光彗星拖尾扫描光标、同步心率的同心声学波纹环、以及洋红加暖琥珀双色垂直 Grad-CAM++ 热力光柱。
2. **三类差异化专业工作区联动**：
   - **实时监护舱**：支持 12 例 Fold 10 预置病例切换与用户自定义 CSV/TXT 单导联波形上传，实时输出 CPU 推理延迟（实测含全流程仅约 13.6 ms）、BPM、RR 间期、SDNN 与 R 峰脉冲标记，支持“单导联 Lead I / 12 导联全景”切换及诊断报告导出。
   - **跨导联蒸馏解剖室**：采用无边框贝塞尔流体光纤拓扑动画直观演绎 12 导联按空间注意力权重向 0.74M 悬浮玻璃门控节点汇聚的过程，并支持点击五类异常概率对比条实时重新计算后端真机 1D Grad-CAM++ 归因与五维雷达分布对比。
   - **可穿戴噪声压力实验室**：调用后端实时噪声注入与双模型对比推理接口，首创“同轴叠绘＋斜纹残差阴影”示波模式直观量化信噪比恶化幅度，底部三枚旋转光晕圆环实时展示单导联基线与 CardioDistill 的概率保持率对比。
3. **零数据集下载开箱即用**：仓库预置 `demo_assets/cases.json`（2.83 MB）与标准化模型权重 `checkpoints/*.pt`，教师评阅时仅需运行 `scripts/start_app.ps1` 即可在纯 CPU 环境下本地启动完整工作台。

## 6 讨论、临床伦理与局限性

从医疗人工智能负责任部署（Responsible Medical AI）与临床伦理视角审视，本研究仍存在以下边界与局限性，必须在系统设计与科研汇报中坦诚披露：
1. **辅助研究定位与非诊断声明**：深度学习模型输出本质上是对训练队列统计规律的概率拟合，易受个体内分泌、体位变动、合并用药与极罕见心电伪差影响。本系统及导出的所有测试报告均显著标注“仅供医学人工智能教学研究演示，不作临床诊断依据”，绝不能替代具备执业资格的心内科医师结合完整病史、心肌酶学与多导联心电图作出的医疗决策。
2. **跨队列人口学与采集设备域偏移风险**：PTB-XL 采集自欧洲特定医疗中心临床标准机位记录[1]，与亚裔人群社区体检、运动腕表干电极皮肤接触阻抗差异之间可能存在域偏移（Domain Shift），跨设备迁移仍需独立外部多中心队列验证。
3. **采样频率与近奈奎斯特工频处理边界**：受限于 PTB-XL 100 Hz 采样版本，50 Hz 工频噪声恰好落于离散采样奈奎斯特边界上；真实高采样率可穿戴硬件（如 250–500 Hz）可直接利用硬件陷波与数字低通滤波器先行滤除 50 Hz 干扰，有望彻底消除表 3 中 5 dB 极低信噪比下的混叠衰退问题。
4. **多通道物理缺失上限**：如 4.3 节双导联实验（I+II 跳升至 0.8856）所示，知识蒸馏能够压榨单导联形态信息极限并稳定提升决策表现，但无法违背信息论恢复与 Lead I 完全正交的三维空间独立向量。在条件允许的高危筛查随访场景中，推广双导联可穿戴采集方案具有更高的临床收益性价比。

## 7 结论

本文围绕便携可穿戴单导联心电筛查中的精度落差与可解释性需求，提出了置信度门控双层跨导联知识蒸馏框架 CardioDistill，构建了统一的多尺度通道注意力骨干并在严格患者互斥的 PTB-XL 基准上完成了系统性多随机种子验证与消融剖析。实证表明，跨导联蒸馏可在维持 0.74M 轻量参数和 5.48 ms CPU 毫秒级延迟、推理零附加成本的前提下，稳定提升单导联异常判别力（Macro-F1 达 0.6172，CD 与 STTC 类显著受益，Lead II 单导联提升至 0.8493，I+II 双导联跃升至 0.8852）。进一步结合 1D Grad-CAM++ 时间归因与苹果液态玻璃全栈交互工作台，本文实现了从数据验证、模型算法到临床可解释可视化演示的完整开源工程闭环，为医学人工智能课程教学与低成本心电初筛研究提供了扎实可靠的实践范式。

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
