# UEmo-D1 轻量蒸馏与选择性回退研究

> 历史实验记录。文中桌面状态与资产路径对应实验当时的版本。当前桌面入口和各方案状态见 [算法总表](ALGORITHM_INVENTORY.md)。部分历史逐片结果、代码和复跑缓存使用本机归档路径。

本研究检验一个部署问题。将 CH-SIMS v2 的负向、中性、正向任务迁移给轻量学生后，能否在学生自行判断一部分片段的同时，将整套级联系统的性能退步限制在预设范围。实验包含独立学生、五组蒸馏消融、两种证据条件和跨域测试。当前桌面默认路线沿用既有模型。

## 相关工作与研究假设

- **UEmo-D1（2026 年 11 月）**使用一次决策位置上的候选概率完成统一多模态情绪判断。本机权重文件头共计 4,733,398,016 个参数，五个权重文件共 9.53 GB。论文的多任务结果与本研究的 CH-SIMS v2 三分类分别使用各自的数据与指标协议。[论文](https://arxiv.org/abs/2611.24481) · [官方权重](https://huggingface.co/wudq/UEmo-D1/tree/main)
- **Light-MER（ACM MM 2026）**通过隐藏状态对齐、Sliced Wasserstein 距离和生成强化学习，将 9B 教师的能力迁移到含编码器的约 855M 学生。其 SIMS v2 结果沿用 MER-UniBench 的 WAF 协议。[论文](https://arxiv.org/abs/2607.12787) · [代码与效率表](https://github.com/GAIR-Lab/Light-MER)
- **HyDRA（EMNLP 2026）**说明模态缺损对各样本的影响不同，按损害程度调整至完整模态教师的纠偏。**PriMD**区分可恢复的共享语义和难恢复的模态特有信息。**Beta-KD（CVPR 2026）**根据不确定性调整教师与数据监督权重。**TAD-CL**在预算约束下使用教师锚定的置信度学习。这些工作限定了样本加权、缺模态蒸馏和置信度分流已有的研究范围。[HyDRA](https://aclanthology.org/2026.emnlp-main.2492/) · [PriMD](https://arxiv.org/abs/2608.30563) · [Beta-KD](https://openaccess.thecvf.com/content/CVPR2026/papers/Sun_Uncertainty-Aware_Knowledge_Distillation_for_Multimodal_Large_Language_Models_CVPR_2026_paper.pdf) · [TAD-CL](https://doi.org/10.1016/j.eswa.2026.134067)

本研究把相同片段在完整输入以及移除画面时的教师概率配对，检验两项可否证的假设。第一，按教师受证据缺失影响的程度调节软标签强度，能否改善同架构学生。第二，固定旧系统在验证集上的自行判断预算后，轻量学生能否接管接近数量的片段，并维持级联效果。在 647 段验证片里，单独移除画面使 UEmo-D1 在 217 段上改变最高类别，整体判对从 441 到 453，中性判对从 51/92 降至 12/92。这也是评价同时约束中性类的依据。实验贡献是这些机制在同片和同预算下的对照证据。

## 算法与实验协议

学生的三个投影分支分别接收 1,024 维 Qwen3-Embedding-0.6B 文字向量、774 维声音特征（768 维 emotion2vec 加 6 维桌面声学统计）与 6 维桌面视觉统计。每路投影到 64 维，在拼接前依可用性掩码置零，再将三位掩码与投影拼接送入融合层。特征标准化只拟合训练集有效数据。融合分类网络有 **135,139 个参数**，检查点约 0.56 MB。加上本地 Qwen 文字嵌入、emotion2vec、SenseVoice ASR、视觉模型和 Silero VAD，约有 **9.28 亿**个权重及常量元素，另用字幕检测器。相比 UEmo-D1 的五份模型权重，学生这部分元素约少 80%。

每个训练片段配成完整与缺画面两例。UEmo-D1 概率由三类 logits 在温度 1.5 下获得。学生结合类别加权的交叉熵与带温度平方系数的 KL 散度。五组训练对照共享特征、模型和随机种子。

| 训练方式 | 软标签来源与权重 |
| --- | --- |
| 硬标签监督 | 蒸馏权重为零 |
| 完整教师蒸馏 | 两种输入均使用同片完整教师概率，权重 0.40 |
| 条件匹配蒸馏 | 分别使用完整与缺画面教师概率，权重 0.40 |
| 标签可靠度加权 | 继续使用条件匹配概率，按教师对真标签的相对概率重分配权重 |
| 证据配对加权 | 在上一项基础上，用两份教师概率的 Bhattacharyya 重合度额外缩放缺画面样本的蒸馏权重 |

标签加权的可靠度为 `0.20 + 0.80 × p(真标签)/max(p)`，缺画面的证据配对项再乘 `0.20 + 0.80 × BC⁴`，其中 `BC = Σ√(p完整 × p缺画面)`。加权变体先按均值归一至目标蒸馏强度 0.40，再封顶于 0.85。完整画面下还测试了推理门控分数 `学生前两类分差 − λ × TV(学生完整概率, 学生去画面概率)` 的消融。

CH-SIMS v2 训练、验证和测试分别为 2,722、647、1,034 段。模型、种子、轮次和初始阈值由开发数据选择。官方测试与开发的片段 ID 隔离，另报告 190 段来源视频未在开发集出现的官方子集。326 段 CMMA 用作跨域测试。初始验证阈值在准确率和 Macro-F1 各低于对照最多 1 个百分点、中性 F1 最多低 2 个百分点的条件下最大化自行判断数。统计报告以来源为单位做配对 bootstrap，重抽 2,000 次，给出 5% 和 95% 分位数。这个区间是当前来源集合上的经验不确定性，跨域部署仍需新校准。

## CH-SIMS v2 五组消融

每格为准确率／Macro-F1／中性 F1，单位均为百分数。学生单跑和旧 UEmo-D1 单跑使用同一批测试片段。

| 模型 | 完整输入 | 缺画面 |
| --- | ---: | ---: |
| 旧 UEmo-D1 单跑 | 69.63／62.77／35.43 | 69.05／58.22／27.75 |
| 硬标签监督 | 72.63／62.96／32.79 | 69.34／60.76／33.61 |
| 完整教师蒸馏 | 72.24／63.85／36.64 | 68.96／61.18／35.74 |
| 条件匹配蒸馏 | 72.15／62.90／33.73 | 69.44／59.16／28.44 |
| 标签可靠度加权 | 72.44／62.85／33.06 | 69.92／60.95／33.48 |
| 证据配对加权 | 72.24／63.05／34.29 | 69.63／61.01／34.31 |

完整教师蒸馏由验证集选中，也在测试的两种条件下取得学生最高 Macro-F1 和中性 F1。与它相比，证据配对加权的 Macro-F1 在完整和缺画面分别低 0.80 和 0.16 个百分点。本轮支持完整教师蒸馏的价值，证据配对加权的额外收益仍缺少一致支持。学生单跑对 UEmo-D1 的准确率点差分别为 +2.61 和 −0.10 个百分点，Macro-F1 点差分别为 +1.08 和 +2.95 个百分点。单跑 Macro-F1 的配对区间下界分别为 −1.73 和 −1.18 个百分点，以 1 个百分点为容忍值时，区间结果不足以确认单跑非劣。

## 回退预算与跨域检验

初始阈值在 CH-SIMS v2 的测试上自行判断 819 段完整片、694 段缺画面片。接生产教师后，准确率为 75.92% 和 74.08%，旧 UEmo-D1 级联分别为 78.34% 和 75.82%。初始阈值超出准确率容忍范围。视频稳定性惩罚的独立消融在完整条件接同一实验教师时自行判断 834 段，准确率为 75.24%。对应无该惩罚的 819 段与 75.44% 也使用同一实验教师。该组结果提示初始覆盖偏高。

随后用旧 UEmo-D1 在**验证集**的自行判断预算 269 段和 143 段重新冻结阈值，再对既有测试集做后续分析。这个操作点使用验证预算，分析时机发生在看到初始测试结果之后。

| 条件 | 旧 UEmo-D1 级联 准确率／Macro-F1／中性 F1 | 学生后续级联 准确率／Macro-F1／中性 F1 | 自行判断数 旧 → 新 |
| --- | ---: | ---: | ---: |
| CH-SIMS v2 完整 | 78.34／68.59／40.37 | 78.72／69.54／42.48 | 469 → 417 |
| CH-SIMS v2 缺画面 | 75.82／66.42／39.45 | 76.02／66.98／40.91 | 249 → 234 |
| CMMA 完整 | 29.75／31.87／17.89 | 30.37／32.56／18.55 | 89 → 102 |
| CMMA 缺画面 | 26.69／29.10／14.94 | 27.30／29.61／16.46 | 38 → 40 |

CH-SIMS v2 相对旧级联的准确率差区间为完整 [−0.20, +0.98]、缺画面 [−0.10, +0.51] 个百分点。Macro-F1 差区间分别为 [+0.02, +1.89] 与 [−0.05, +1.21]。中性 F1 下界分别为 −0.06 和 0.00 个百分点。这组后续区间落在设定容忍线内，同时新系统在 CH-SIMS v2 回退更多次。190 段来源隔离子集中，完整条件旧／新级联的 Macro-F1 为 63.15%／64.07%，缺画面时同为 57.05%。在报告里用测试排序匹配自行判断数量的分支仅供描述。

CMMA 完整输入时学生单跑准确率 32.21%，旧 UEmo-D1 单跑 45.71%。这一差距说明独立学生的跨域泛化仍是主要局限，也解释了为何本轮只保留实验入口。

## 计时范围

准备好特征后，学生分类网络在 CPU 上逐段前向用时约 0.1–0.2 毫秒，测量 250 次。12 段相同的原始媒体上，学生 CPU 预处理的热态 P50／P95 为 **3.133／5.854 秒**，学生 CUDA 预处理为 **1.219／1.849 秒**。两种学生路径的分类在 12 段上一致。此前同片段 CPU 预处理加热态 UEmo-D1 GPU 推理的分段计时合计为 **2.445／4.524 秒**。记录来自不同会话，均以主分支为计时边界。CUDA 结果同时反映模型缩小与预处理设备变化。整套级联还需要计入实际回退耗时。

## 复现入口

以下命令在项目根目录的 PowerShell 执行。准备阶段使用本机登记过的媒体缓存、UEmo-D1 完整及缺画面输出、教师基线、已安装的 Qwen3-Embedding-0.6B 本地服务。CMMA 对照读取同一输出目录下已有的 `cmma-uemo-media`、`cmma-uemo-complete` 和 `cmma-uemo-no-visual`。示例沿用已有目录，在重算前应另存既有产物。

```powershell
$studentPython = '.venv\Scripts\python.exe'
& $studentPython -m scripts.prepare_uemo_student_features --splits train valid test cmma --cmma-cohort cmma_326
& $studentPython -m scripts.chsims_uemo_student_experiment fit --epochs 24 --width 64 --seeds 13 23 43
& $studentPython -m scripts.chsims_uemo_student_experiment calibrate-stability
& $studentPython -m scripts.chsims_uemo_student_experiment score
& $studentPython -m scripts.chsims_uemo_student_experiment calibrate-coverage
& $studentPython -m scripts.chsims_uemo_student_experiment score
$studentCudaPython = '.runtime\chsims-teacher\venv\Scripts\python.exe'
& $studentCudaPython -m scripts.run_uemo_student --encoder-device cuda --timing-manifest '.runtime\uemo-d1\desktop-timing\manifest.json' --limit 12 --output '.runtime\uemo-d1\student\student-raw-cuda-timing.json'
```

拟合、阈值与指标详见 `.runtime/uemo-d1/student/frozen-student-study.json` 和 `.runtime/uemo-d1/student/student-test-results.json`。原媒体计时配对见 `.runtime/uemo-d1/student/student-raw-paired-reference.json`。
