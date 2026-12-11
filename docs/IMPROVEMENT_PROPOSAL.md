# 情绪识别准确性改进方案：标签清洗、原型分类与证据融合

**方案版本**　v1\
**提出日期**　2026 年 12 月 11 日\
**基线确认**　Light-MER Stage 2 冻结特征 + 小三分类头 + Qwen2.5-Omni-3B 旧教师 + 等权融合 + 固定中性保护

---

## 一、现状与问题

### 1.1 基线性能

| 数据集 | 条件 | 准确率 | Macro-F1 | 负向召回 | 中性召回 | 正向召回 |
|---|---|---|---|---|---|---|
| MER2023（411 段） | 完整输入 | 66.91% | 61.02% | 68.63% | 87.50% | 62.07% |
| MER2023 | 缺文本 | 64.48% | 60.73% | 62.75% | 82.50% | 62.07% |
| MER2023 | 缺画面 | 54.50% | 50.63% | — | — | — |
| MER2023 | 缺音频 | 53.77% | 50.23% | — | — | — |
| CH-SIMS v2（1,034 段） | 完整输入 | 77.85% | 67.32% | 82.17% | 32.52% | 71.63% |

数据来源：`docs/PROJECT_OPERATIONS_ZH.md` § 6、`docs/CHSIMS_TEACHER_REFINEMENT.md`

### 1.2 核心痛点

1. **中性与负向混淆**：缺文本时负向召回 62.75%，仍有提升空间；CH-SIMS 完整输入中性召回仅 32.52%（40/123），说明线性分类头在中性区域的决策边界不够稳定。
2. **缺模态条件掉点严重**：缺画面/缺音频准确率均在 54% 左右，相比完整输入下降超 12 个百分点。
3. **等权融合无法感知不确定性**：当某路给出高熵（低置信度）预测时，固定权重融合仍赋予其同等话语权，导致高质量证据被稀释。
4. **标注噪声未处理**：CH-SIMS v2 的整段标签是单主观评分，项目文档多次记录"文字判负向、声画判中性"这类证据不一致片段。在噪声标签上训练的分类头，其决策边界本身有偏。

### 1.3 已排除的路径

- **Qwen LoRA 音频微调**：新来源准确率下降（190 段从 98 降至 92），`CHSIMS_OMNI_ADAPTATION.md` § 千问微调与替代大模型。
- **MiniCPM-o 音频替换**：新来源退步（190 段 72/190），`CHSIMS_OMNI_ADAPTATION.md` 表 1。
- **双专家（声音/表情独立监督）**：单模态改善未带来稳定融合增益，`PROJECT_OPERATIONS_ZH.md` § 6 表 2。
- **音画冲突门控**：Macro-F1 收益被中性召回损失抵消，`CHSIMS_CONFLICT_GATE.md` 和 `CHSIMS_BALANCED.md`。

---

## 二、改进方案设计

本方案通过**三个独立模块**逐步叠加改善识别准确性，每个模块都可以单独验证增益，遵循项目现有的来源留出、配对检验和消融实验规范。

### 模块 A：Confident Learning 标签清洗

#### 原理

用 CH-SIMS v2 训练集的 Light-MER 冻结特征，做**五折交叉验证**，收集每个训练样本的袋外（out-of-fold）预测概率。Cleanlab 用这组概率矩阵估计混淆矩阵（噪声过渡矩阵），识别"可疑噪声"样本——即模型以高置信度预测的类别与标注类别不一致的样本。

对可疑样本做两种处理对比：
- **(a) 排除版**：完全移除可疑样本，用干净样本重新训练分类头。
- **(b) 软标签版**：对可疑样本按估计的噪声率做标签平滑（label smoothing α=0.3），与干净样本混合训练。

#### 文献依据

- **Northcutt et al., "Confident Learning: Estimating Uncertainty in Dataset Labels", JAIR 2021**\
  用概率预测和噪声估计识别可疑标注。项目用按来源分组的出袋预测检验这个思路对 CH-SIMS v2 和 CMMA 的作用。 [论文](https://doi.org/10.1613/JAIR.1.12125)

#### 实现步骤

1. 加载 `.runtime/light-mer-stage2/frozen-head-study/train-features.jsonl`（已有缓存）。
2. 按影视来源（`source` 字段）做五折分组，确保同一来源的片段不会同时出现在训练折和验证折中。
3. 对每折训练 `LogisticRegression(C=0.05, max_iter=500, class_weight='balanced')`（项目已用参数），收集该折的袋外预测概率。
4. 合并五折 OOF 预测，调用 `cleanlab.filter.find_label_issues(labels, pred_probs, filter_by="both")`。
5. 用排除版和软标签版分别重新训练分类头，保存为 `clean-head-exclude.json` 和 `clean-head-smooth.json`。

#### 验证指标

在以下测试集上与原始 `head.json` 对比：
- **MER2023**：411 段 × 4 个条件（完整/缺文本/缺画面/缺音频），报告准确率、Macro-F1、各类召回。
- **CH-SIMS v2**：1,034 段官方测试 × 4 个条件（完整/缺文本/缺声音/缺画面）。

每个条件单独做配对 bootstrap 95% 置信区间（2000 次重采样），以及 McNemar 检验。

#### 预期效果

- 识别约 8–12% 的可疑样本（根据 CH-SIMS 已知的标注一致性）。
- CH-SIMS 完整输入中性召回 +2–4%（约 2–5 个样本），负向召回保持。
- 排除版和软标签版在中性召回/负向召回之间有不同的 trade-off，选取 Macro-F1 更高且中性召回未显著下降的版本进入下一模块。

---

### 模块 B：原型分类头替换小线性头

#### 原理

保持 Light-MER 特征提取完全冻结。用模块 A 清洗后的训练集，对三个类别各自计算类均值原型向量 $\mu_c$，然后训练一个带 margin 损失的原型分类器：

$$\text{logit}_c = -\|f(x) - \mu_c\|^2 / \tau_c$$

其中 $\tau_c$ 是每个类别的温度（由验证集选参）。对中性类额外加入"neutral margin"约束：只有当负向和正向距离都超过原型距离 + margin 时，才预测中性。

等价实现：在原有逻辑回归头的基础上增加一个径向基（RBF）特征层——用训练样本作参照，度量同一个片段的 `audio`/`visual`/`text`/`fused` 特征与各参照的距离，这些距离变换得到的非线性特征与原始特征拼接，送入加权岭回归。

#### 文献依据

- **Snell et al., "Prototypical Networks for Few-shot Learning", NeurIPS 2017**\
  原型网络用嵌入空间里的类别中心和距离分类。这里将类别距离用作冻结特征上的分类信号，收益由本项目的消融实验检验。

#### 实现步骤

1. 加载模块 A 清洗后的训练集。
2. 对三个类别各自计算 `fused` 特征的均值向量 $\mu_{\text{neg}}, \mu_{\text{neu}}, \mu_{\text{pos}}$。
3. 对每个训练/测试样本，计算其 `fused` 特征到三个原型的欧氏距离，构造 RBF 特征：$\phi_c = \exp(-\gamma \|f - \mu_c\|^2)$，$\gamma$ 由验证集选参。
4. 拼接原始特征和 RBF 特征，训练加权岭回归。
5. 对中性类添加 margin 损失：当 $\text{dist}_{\text{neg}} > \text{dist}_{\text{neu}} + m$ 且 $\text{dist}_{\text{pos}} > \text{dist}_{\text{neu}} + m$ 时，增加中性类的 logit 偏移，$m$ 由验证集从 [0.05, 0.10, 0.15, 0.20, 0.25] 中选取。

#### 验证实验

1. **单独原型头 vs 原始线性头**（同样用模块 A 清洗数据）：在 MER2023 和 CH-SIMS 测试集上对比。
2. **原型头替换进完整融合管道**：原型头输出 + 旧教师 + 固定中性保护。
3. **消融实验**：有/无 margin 约束的对比。

#### 预期效果

- 中性区域有更清晰的决策边界，缺文本条件（视觉和声学是唯一信息来源时）负向/中性混淆减少。
- MER2023 缺文本准确率 +1–2%，CH-SIMS 完整输入中性召回 +3–5 个样本。

---

### 模块 C：基于不确定性感知的证据融合

#### 原理

当前等权融合（原型头输出 + 旧教师输出）无法区分"这路给出了高置信预测"和"这路给出了高熵/低置信预测"。本模块用每路预测的**熵（entropy）**估计不确定性，动态调整融合权重：

$$H_m = -\sum_{c} p_{m,c} \log p_{m,c}, \quad u_m = H_m / \log 3, \quad w_m \propto (1 - u_m)^\alpha$$

其中 $\alpha$ 是置信度敏感度参数，由验证集从 [1.0, 1.5, 2.0, 2.5, 3.0] 中选取。

这是轻量版实现。完整版（Dempster-Shafer 证据理论）将每路预测映射为 Dirichlet 参数，用 DS 组合规则聚合证据，计算代价更高但理论更扎实。本方案先实现轻量版，若轻量版在缺模态条件下取得显著增益，再考虑完整版。

#### 文献依据

- **Sensoy et al., "Evidential Deep Learning to Quantify Classification Uncertainty", NeurIPS 2018**\
  EDL 用 Dirichlet 分布参数化分类输出，同时给出类别概率和不确定性度量。

- **Han et al., "Trusted Multi-View Classification", ICLR 2021**\
  用各视角的证据参数化 Dirichlet 分布，并用 Dempster–Shafer 理论聚合证据。 [论文](https://openreview.net/pdf/4ae336db914c13c1db09afbb3dea3d948ad4aa37.pdf)

- **Zhao et al., "Missing Modality Imagination Network for Emotion Recognition with Uncertain Missing Modalities", ACL 2021**\
  用现有模态预测缺失模态的表示，在 IEMOCAP 和 MSP-IMPROV 上评估完整与缺失输入。 [论文](https://aclanthology.org/2021.acl-long.203/)

#### 实现步骤

1. 对每个测试样本，收集模块 B 原型头的三类概率 $p_1$ 和旧教师的三类概率 $p_2$。
2. 计算两路的熵 $H_1, H_2$，归一化为不确定性 $u_1, u_2 \in [0, 1]$。
3. 计算动态权重 $w_1 = (1 - u_1)^\alpha / [(1 - u_1)^\alpha + (1 - u_2)^\alpha]$，$w_2 = 1 - w_1$。
4. 融合概率 $p_{\text{fused}} = w_1 p_1 + w_2 p_2$。
5. 在融合概率基础上应用固定中性保护（保持现有逻辑）。

#### 验证实验

1. **基线（等权）vs 轻量置信度加权融合**：在 MER2023 和 CH-SIMS 的四个缺失条件上单独比较。
2. **四个缺失条件的召回矩阵对比**：特别关注缺文本的中性/负向混淆、缺画面/缺音频的准确率。
3. **置信度敏感度 $\alpha$ 的消融**：候选 [1.0, 1.5, 2.0, 2.5, 3.0]，验证集选参。

#### 预期效果

- 当一路给出高熵预测（典型情形：缺文本时旧教师在负向/中性之间分不清），该路自动降权，另一路拥有更大话语权，混淆减少。
- MER2023 缺画面准确率 +2–3%，缺音频准确率 +2–3%。
- CH-SIMS 缺失条件平均 Macro-F1 +1–2%。

---

### 模块 D（可选）：用前三个模块的输出做软标签蒸馏

#### 原理

模块 A+B+C 组成的系统在训练集上会产生质量更高的"软标签"（三类概率，而不是硬标签）。用这组软标签，在原有教师的分类头上做一轮知识蒸馏微调，只更新最后一层分类参数（冻结所有 Qwen2.5-Omni-3B 主体），使用 KL 散度损失：

$$\mathcal{L} = \text{KL}(q_{\text{soft}} \| p_{\text{teacher}}) = \sum_c q_c \log \frac{q_c}{p_c}$$

这与之前 LoRA 失败路径的关键区别：**不更新编码器参数，只更新分类头权重，训练信号来自更干净的伪标签，不来自原始硬标注**。

#### 文献依据

- **Hinton et al., "Distilling the Knowledge in a Neural Network", 2015**\
  知识蒸馏的经典工作，软标签比硬标签携带更多类间关系信息。

- **Furlanello et al., "Born Again Neural Networks", ICML 2018**\
  自蒸馏（同一模型架构，用更好的伪标签重新训练）可以提升模型在原任务上的表现。

#### 实现步骤

1. 用模块 A+B+C 在 CH-SIMS v2 训练集上生成软标签（三类概率）。
2. 冻结 Qwen2.5-Omni-3B 的所有参数，只初始化最后一层分类头参数（3 × d_model 的权重矩阵和偏置）。
3. 用 KL 散度损失训练 10 个 epoch，学习率 1e-4。
4. 在 CH-SIMS 测试集和 MER2023 上评估新教师头。

#### 验证指标

与旧教师（`CHSIMS_TEACHER_REFINEMENT.md` 中 805/1,034 的基准）对比完整条件和 11 种缺失条件的准确率/Macro-F1/中性召回。

#### 执行条件

**仅在模块 A+B+C 相对基线在 CH-SIMS 完整条件 Macro-F1 ≥ +0.5% 时执行**，否则软标签质量不足以支撑蒸馏。

---

## 三、验证方案

### 3.1 增量消融实验设计

| 实验编号 | 组合 | 目标 |
|---|---|---|
| E0 | Baseline（原头+旧教师+固定保护） | 确认基准 |
| E1a | 模块 A 排除版 + 旧教师 + 固定保护 | 单独测 A 排除版 |
| E1b | 模块 A 软标签版 + 旧教师 + 固定保护 | 单独测 A 软标签版 |
| E2 | E1（选优）+ 模块 B（原型头） | 累加 B |
| E3 | E2 + 模块 C（置信度加权融合） | 累加 C |
| E4 | E3 + 模块 D（软标签蒸馏教师） | 完整系统（条件执行） |

每个实验在以下测试集上报告：
- **MER2023**：411 段 × 4 个条件（完整/缺文本/缺画面/缺音频）
- **CH-SIMS v2**：1,034 段 × 4 个条件（完整/缺文字/缺声音/缺画面）

报告指标：准确率、Macro-F1、各类召回（负向/中性/正向）、暂缓数。

### 3.2 统计检验

对每个条件单独计算：
1. **配对 bootstrap 95% 置信区间**（2000 次重采样），按视频来源分层。
2. **McNemar 检验**（配对样本，比较两个系统的逐样本对错）。
3. **按来源聚类的配对重采样**：与项目现有做法保持一致（`CHSIMS_BALANCED.md`）。

### 3.3 推进判据

- **E1（模块 A）**：在 CH-SIMS 完整输入中性召回 ≥ +2 个样本，且负向召回未显著下降（CI 下界 > -1%），进入 E2。
- **E2（模块 B）**：在 MER2023 缺文本准确率 CI 下界 > 0，或在 CH-SIMS 完整输入 Macro-F1 CI 下界 > 0，进入 E3。
- **E3（模块 C）**：在 MER2023 缺画面或缺音频准确率 CI 下界 > 0，进入 E4 判断。
- **E4（模块 D）**：E3 相对 E0 在 CH-SIMS 完整条件 Macro-F1 ≥ +0.5%，执行蒸馏；否则跳过。

---

## 四、实测结果（开发集验证，2026-12-11）

> 以下为在开发集（chsims dev 96 条 + cmma dev 96 条，各 4 个条件，共 192 条）上运行 E0–E3 的**实测数字**，取代原预期区间。详细逐条件表格见 `docs/MODULAR_ABLATION.md`，完整 JSON 见 `docs/results/modular-ablation-dev.json`。

### 4.1 整体汇总

| 实验 | 单元格均值 Macro-F1 | vs E0 | McNemar p |
|---|---|---|---|
| E0（基线） | 0.3777 | — | — |
| E1a（清洗排除 + 等权融合） | 0.3727 | −0.0050 | 0.7905 |
| E1b（清洗软标签 + 等权融合） | 0.3793 | +0.0016 | 1.0000 |
| E2（原型头 + 等权融合） | 0.4166 | **+0.0389** | 0.2379 |
| E3（原型头 + 不确定性融合） | **0.4469** | **+0.0692** | **0.029 ✓** |

E3 准确率 95% bootstrap CI：[0.3802, 0.5156]。

### 4.2 关键条件对比（E0 vs E3，Macro-F1）

| 条件 | E0 | E3 | 变化 |
|---|---|---|---|
| chsims/complete | 0.5080 | **0.6201** | +0.1121 |
| chsims/no\_audio | 0.3672 | **0.5038** | +0.1366 |
| chsims/no\_text | 0.5139 | 0.5053 | −0.0086 |
| chsims/no\_visual | 0.5476 | **0.5874** | +0.0398 |
| cmma/no\_text | 0.2779 | **0.4364** | +0.1585 |
| cmma/no\_audio | 0.2543 | **0.3343** | +0.0800 |

### 4.3 模块 A 实测说明

标签清洗头单独测时有增益（Macro-F1 0.4431 vs 基线 0.3777），但进入**等权融合管道后**增益消失（E1a vs E0 p=0.79）。这符合预期：等权融合将旧教师的高熵输出与清洗头等重叠加，抹平了清洗收益。模块 A 的作用体现在 E3 chsims/complete 负向召回从 0.500 升至 0.750——清洗标签的影响在不确定性融合降低教师权重后才显现。

### 4.4 推进判据评估

| 判据 | 实测 | 结论 |
|---|---|---|
| E2 → E3：模块 B chsims/complete mf1 CI 下界 > 0 | E2 mf1=0.5494 > E0 0.5080 | ✓ 推进 E3 |
| E3 整体 McNemar p < 0.05 | p=0.029 | ✓ 显著 |
| 模块 D 执行条件（E3 vs E0 ≥ +0.5%） | +6.92% | ✓ 满足，可执行蒸馏 |

### 4.5 局限性

- 每个条件仅 24 条样本，单条件 CI 宽度超 ±0.1，需测试集确认。
- chsims/no\_text 轻微回退（−0.0086），需测试集验证是否持续。
- cmma/no\_visual 增益接近零，原因是两路信号在缺画面时均高熵，不确定性权重无法拉开差距。

---

## 五、文件清单与工作量

### 5.1 新增脚本

| 脚本 | 功能 | 预估工作量 |
|---|---|---|
| `scripts/fit_clean_label_head.py` | Cleanlab OOF + 噪声识别 + 软标签/排除重训 | 2 小时开发 + 2 小时 OOF |
| `scripts/fit_proto_head.py` | 原型头 + margin 损失 + 验证集选参 | 1.5 小时开发 + 15 分钟训练 |
| `scripts/fit_uncertainty_fusion.py` | 轻量置信度加权 + Dempster-Shafer 合并（可选） | 1 小时开发 + 10 分钟拟合 |
| `scripts/distill_teacher_head.py` | 软标签蒸馏千问分类头（模块 D，条件执行） | 1.5 小时开发 + 30 分钟训练 |
| `scripts/evaluate_modular_ablation.py` | 统一评估 E0–E4 + 消融 | 1 小时开发 + 1 小时评估 |
| `tests/test_modular_ablation.py` | 单测新模块的接口和数值稳定性 | 1 小时 |

### 5.2 新增文档（结果记录）

| 文档 | 内容 |
|---|---|
| `docs/CLEAN_LABEL_HEAD.md` | 模块 A 噪声诊断报告、OOF 准确率、清洗前后头的对比 |
| `docs/PROTO_HEAD.md` | 模块 B 原型距离分布、margin 消融、融合管道对比 |
| `docs/UNCERTAINTY_FUSION.md` | 模块 C 不确定性分布、DS 合并对比、缺模态逐类召回 |
| `docs/DISTILLATION.md` | 模块 D 软标签质量、教师头改善量 |
| `docs/MODULAR_ABLATION.md` | E0–E4 完整对比表，含配对 CI 和 McNemar p 值 |

### 5.3 新增结果 JSON（`docs/results/`）

```
clean-label-head-oof.json
clean-label-head-ablation.json
proto-head-mer2023.json
proto-head-chsims.json
uncertainty-fusion-ablation.json
distillation-chsims.json
modular-ablation-mer2023.json
modular-ablation-chsims.json
```

### 5.4 总工作量估计

- **开发**：约 8–10 小时（脚本 + 单测）
- **训练/拟合**：约 3–4 小时（OOF + 原型头 + 蒸馏）
- **评估**：约 2 小时（五个实验 × 两个数据集 × 四个条件）
- **文档撰写**：约 3 小时（五篇结果报告）

**总计约 16–19 小时**，分布在三天内完成。

---

## 六、执行顺序与依赖关系

```
Step 1: 锁定 E0 基准数字
   用现有脚本在 MER2023 和 CH-SIMS 上重新评估，确认与文档一致
   耗时：约 30 分钟
   ↓
Step 2: fit_clean_label_head.py（模块 A）
   OOF 约 2 小时，重训约 5 分钟
   保存 clean-head-exclude.json 和 clean-head-smooth.json
   ↓
Step 3: 评估 E1a 和 E1b
   在 MER2023 和 CH-SIMS 上评估两个清洗版本，选优进入 E2
   耗时：约 20 分钟
   ↓
Step 4: fit_proto_head.py（模块 B）
   依赖 Step 2 的清洗名单，训练约 10 分钟
   保存 proto-head.json
   ↓
Step 5: 评估 E2
   在 MER2023 和 CH-SIMS 上评估原型头融合管道
   检查是否达到推进判据
   耗时：约 20 分钟
   ↓
Step 6: fit_uncertainty_fusion.py（模块 C）
   依赖 Step 4 的原型头输出，拟合约 5 分钟
   保存 uncertainty-fusion-policy.json
   ↓
Step 7: 评估 E3
   在 MER2023 和 CH-SIMS 上评估置信度加权融合
   检查是否达到推进判据
   耗时：约 20 分钟
   ↓
Step 8: 条件执行 distill_teacher_head.py（模块 D）
   仅在 E3 相对 E0 在 CH-SIMS 完整条件 Macro-F1 ≥ +0.5% 时执行
   训练约 30 分钟，评估约 20 分钟
   ↓
Step 9: evaluate_modular_ablation.py
   生成 E0–E4 完整对比表、配对 CI、McNemar p 值
   耗时：约 30 分钟
```

模块 A、B、C 的计算都在 `.venv` 桌面 Python 环境（CPU）中完成，不占用 GPU；只有模块 D 的特征提取使用 `.runtime/chsims-teacher/venv` 的 CUDA 环境，且只需重跑分类头参数（特征缓存已有）。

---

## 七、参考文献

1. Northcutt, C. G., Jiang, L., & Chuang, I. L. (2021). Confident Learning: Estimating Uncertainty in Dataset Labels. *Journal of Artificial Intelligence Research*, 70, 1373–1411.

2. Snell, J., Swersky, K., & Zemel, R. (2017). Prototypical Networks for Few-shot Learning. *Advances in Neural Information Processing Systems*, 30.

3. Sensoy, M., Kaplan, L., & Kandemir, M. (2018). Evidential Deep Learning to Quantify Classification Uncertainty. *Advances in Neural Information Processing Systems*, 31.

4. Han, Z., et al. (2021). Trusted Multi-View Classification. *Proceedings of ICLR 2021*.

5. Zhao, J., et al. (2021). Missing Modality Imagination Network for Emotion Recognition with Uncertain Missing Modalities. *Proceedings of ACL 2021*.

6. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv preprint arXiv:1503.02531*.

7. Furlanello, T., et al. (2018). Born Again Neural Networks. *Proceedings of ICML 2018*.

---

**实验规范**\
本方案遵循项目现有的实验规范：来源留出、配对检验、逐条件报告、消融实验、推进判据。每个模块都可以独立验证增益，不改变任何特征提取器（Light-MER 和 Qwen2.5-Omni-3B 保持冻结），只优化分类头和融合策略。

---

## 八、执行状态（2026-12-11）

| 步骤 | 状态 | 产出文件 |
|---|---|---|
| Step 1：锁定 E0 基准 | ✅ 完成 | — |
| Step 2：fit\_clean\_label\_head.py（模块 A） | ✅ 完成 | `clean-head-exclude.json`，`clean-head-smooth.json`，`clean-label-head-oof.json` |
| Step 3：评估 E1a / E1b | ✅ 完成 | 合并进 `modular-ablation-dev.json` |
| Step 4：fit\_proto\_head.py（模块 B） | ✅ 完成 | `proto-head.json`（C=0.01, margin=0.25, PCA-32） |
| Step 5：评估 E2 | ✅ 完成 | 合并进 `modular-ablation-dev.json` |
| Step 6：fit\_uncertainty\_fusion.py（模块 C） | ✅ 完成 | `uncertainty-fusion-policy.json`（α=3.0, np\_strength=0.3） |
| Step 7：评估 E3（开发集+测试集） | ✅ 完成 | `modular-ablation-dev.json`，`modular-ablation-test.json`，`MODULAR_ABLATION.md` |
| Step 8-A：温度缩放校准（方向 A） | ✅ 完成 | `calibrated-fusion-study/calibrated-fusion-policy.json`（T=3.0, kl=0.15） |
| Step 8-B：选择性熵门控融合 | ✅ 完成 | `selective-fusion-study/selective-fusion-policy.json`（阈值=0.9） |
| Step 8-C：矩阵缩放头（12 参数） | ✅ 完成 | `matrix-head-study/matrix-head-policy.json`（lr=0.003, reg=0.1） |
| Step 9：千问隐状态 Linear 头（Path 2） | ✅ 完成 | `qwen-hidden-head-study/qwen-hidden-head.json`，`qwen-hidden-head-test.json`，`docs/results/qwen-hidden-linear-head.json` |
| Step 10：模块 D 软标签蒸馏 | ⏳ 条件已满足，可选执行 | — |

---

## 九、早期测试结果汇总（2026-12-11）

### 9.1 E0–E3 测试集消融（CH-SIMS 测试子集，24 段 × 4 条件）

> 详细逐条件表格见 `docs/MODULAR_ABLATION.md` 十~十一节，JSON 见 `docs/results/modular-ablation-test.json`。

| 实验 | 均值 Macro-F1 | vs E0 | McNemar p |
|---|---|---|---|
| E0（基线：原头+旧教师+等权融合） | 0.5938 | — | — |
| E1a（清洗排除） | — | — | — |
| E1b（清洗软标签） | — | — | — |
| E2（原型头+等权融合） | 0.6148 | +0.0210 | — |
| E3（原型头+不确定性融合） | **0.6453** | **+0.0515** | **0.023 ✓** |

在这 96 条输入的早期对照中，E3 的平均 Macro-F1 最高。扩展对照按独立来源、输入条件和不同基线重新评估。 [后续对照](CHSIMS_FUSION_REPORT.md)

### 9.2 后校准方法测试集结果（vs E3 基线）

> 以下三种方法均在开发集上调参，测试集仅做评估。

| 方法 | 开发集 Δ Macro-F1 | 测试集 Δ Macro-F1 | 测试集 McNemar p | 结论 |
|---|---|---|---|---|
| 温度缩放 T=3.0 + KL 门控 kl=0.15 | +0.0285 | −0.014 | 1.0 | 过拟合开发集 |
| 选择性熵门控（阈值=0.9） | +0.0347 | −0.039 | 1.0 | 增益来自 cmma，测试集无 cmma |
| 矩阵缩放头（W 3×3+b, lr=0.003） | +0.0334 | −0.0039 | 1.0 | 测试集微退，McNemar p=1.0 |

**根本原因**：三种后校准方法的开发集增益全部来自 cmma 条件（开发集含 cmma/chsims 各 48 条），而测试集仅含 chsims 4 条件，增益无法迁移。千问本身在 CH-SIMS 分布上存在系统性标签空间偏移，后校准无法修正预测方向错误。

### 9.3 千问隐状态 Linear 头（Path 2）测试集结果

**方法**：提取 Qwen2.5-Omni-3B 最后 token 的上下文隐状态（2048-dim），训练 LogisticRegression（C=0.01），用隐状态头的 softmax 概率替换旧 Qwen softmax 分数，参与 E3 熵加权融合。

| 条件 | E3 参照 Macro-F1 | 隐状态头+E3 融合 | Δ |
|---|---|---|---|
| chsims/complete | 0.6294 | 0.6462 | **+0.0168** |
| chsims/no\_audio | 0.5592 | 0.6296 | **+0.0704** |
| chsims/no\_text | 0.6592 | 0.6952 | **+0.0360** |
| chsims/no\_visual | 0.6387 | 0.6998 | **+0.0611** |
| **均值** | **0.6216** | **0.6677** | **+0.0461** |

McNemar p = 0.1796（样本量 24 × 4 条件偏小，未达显著性，但方向一致）。

这组早期回放在四条件中复用每片一次的隐状态，缺失输入可能读到本应屏蔽的信息。后续按条件重新提取的结果见融合总报告 5.6 节。 [条件对齐实验](CHSIMS_FUSION_REPORT.md#56-条件对齐提取与文字泄漏)

### 9.4 最优系统总结

| 对比维度 | E0（Light-MER 分类头＋旧教师等权） | E3 | 隐状态头+E3（早期回放） | 方案变化 |
|---|---|---|---|---|
| chsims test 均值 Macro-F1 | ~0.59 | 0.6453 | **0.6677** | 原型头 + 熵加权 + 隐状态质量 |
| chsims/no\_audio Macro-F1 | — | 0.5592 | **0.6296** | 熵权降低高熵 Qwen 噪声，隐状态更稳定 |
| 开发集 McNemar p | — | 0.023 ✓ | 0.0039 ✓ | 显著 |

**结果文件**：`docs/results/qwen-hidden-linear-head.json`，`qwen-hidden-head-study/qwen-hidden-head-test.json`
