# 算法总表

已部署表示当前桌面有对应入口，分为默认策略和可选策略。候选表示保留研究价值，仍需补齐验证。未通过表示该次实验未达到预定的替换条件，结论适用于表中所列数据和协议。

## 已部署

| 算法或模块 | 入口与范围 | 文档及结果 |
| --- | --- | --- |
| 实时轻量观察与证据融合 | 摄像头与麦克风按时间对齐。YuNet 定位人脸，EmotiEffLib 和 Emotion2Vec 提供声画线索，Silero VAD 检出语音，经许可才用 SenseVoiceSmall 转写。默认按质量加权，有匹配校准参数时可选校准融合。 | [架构](ARCHITECTURE.md) · [缺路与暂缓](MISSING_MODALITIES.md) · [校准验证](CALIBRATION.md#拟合和验证) · [RAVDESS 消融](results/ravdess-calibration-ablation.json) |
| Light-MER＋旧教师＋固定中性保护 | **音视频整段默认**。Light-MER 冻结分类头和旧教师等权融合，原始 Light-MER 或分类头支持中性时使用固定保护。授权的实时片段复核也可走此链路。 | [运行方式](PROJECT_OPERATIONS_ZH.md#2-桌面接入了什么) · [融合代码](../emotion_assistant/light_mer_legacy_fusion.py) · [MER2023 四条件](MER2023_EVALUATION_ZH.md#正式基线) · [400 行回放](CHSIMS_FUSION_REPORT.md#99-400-行同片对照) |
| 单 Light-MER Stage 2 | 桌面可选「Light-MER 整段识别」，也是 MER2023 的单模型对照。 | [运行方式](PROJECT_OPERATIONS_ZH.md#3-light-mer-在哪里怎么单独用) · [同片结果](MER2023_EVALUATION_ZH.md#正式基线) |
| 浅层固定 v1、浅层自适应 v2 | 桌面可选。v1 采用固定权重，v2 对模态分数做校准并按证据调权。 | [v1 文档](CHSIMS_FOUNDATION.md) · [v1 结果](results/chsims-foundation-fusion.json) · [v2 文档](CHSIMS_ADAPTIVE.md) · [v2 结果](results/chsims-adaptive-fusion.json) |
| 有序片段教师、教师＋千问保守复核 | 桌面可选。有序教师使用本地 Qwen2.5-Omni-3B 和分路证据。保守复核可要求回查已有证据，缺失输入的复核增益仍待逐条件实测。 | [教师文档](CHSIMS_TEACHER_SEGMENT_SUPERVISION.md) · [教师结果](results/chsims-teacher-segment-supervision.json) · [复核文档](CHSIMS_TEACHER_MODEL_REVIEW.md) · [独立原片复测](CHSIMS_TEACHER_MODEL_REVIEW.md#9-个独立中文来源的原始视频复测) |
| 文本识别与本地千问复核 | 桌面可选 Ollama Qwen3 8B 复核；原有文本分类、维度估计和文件级强度另有对应结果。 | [模型](MODELS.md) · [中英文评测](QWEN_BENCHMARK.md) · [GoEmotions](results/goemotions-release.json) · [CPED](results/cped-qwen-paired.json) · [转写与强度](ASR_INTENSITY_STUDY.md) |
| 可信前后测与调节反馈 | 用户确认提示和活动，程序保留即时、延迟自评。真人交叉对照已有入口和协议，调节效果需用实际参与者结果评估。 | [可信比较](RELIABLE_LOOP.md) · [调节流程](REGULATION_LOOP.md) · [真人交叉对照](CROSSOVER_STUDY.md) · [对话试验记录](results/regulation-chat-pilot.json) |

## 研究候选

| 算法 | 现有证据与待验证项 | 文档及结果 |
| --- | --- | --- |
| Light-MER 分类头与独立千问等权融合 | 等权融合可以继续检验。400 行回放日志中名为 E0 的实际是 **Light-MER 分类头＋原始 Light-MER Stage 2**。早期出袋、嵌套验证、门控和路由脚本也将缓存的 `baseline.scores` 当作千问分数，实际来源是 Light-MER Stage 2。独立千问版需要用来源可核对的教师分数重新配对验证。 | [来源核对与三组结果](CHSIMS_FUSION_REPORT.md#99-400-行同片对照) · [400 行评分源码](../scripts/_e0_vs_legacy_full.py) · [归档结果](results/e0-vs-legacy-full-400.json) |
| Light-MER 分类头＋旧教师等权融合，关闭中性保护 | 400 行回放中，准确率和 Macro-F1 为 63.75% 和 57.28%，中性召回为 22/88。保留为消融对照，部署验收还需在独立数据上同时检查中性误报和漏报。 | [三组结果](CHSIMS_FUSION_REPORT.md#99-400-行同片对照) · [归档结果](results/e0-vs-legacy-full-400.json) |
| 原型头与 E3 熵加权 | 在早期开发集有局部增益，独立测试的增益未稳定复现。需要使用明确区分 Light-MER 与教师输出的验证数据。 | [模块化消融](MODULAR_ABLATION.md) · [开发结果](results/modular-ablation-dev.json) · [测试结果](results/modular-ablation-test.json) |
| UEmo-D1 完整教师软标签蒸馏学生 | 历史候选。完整教师蒸馏在学生对照中得分较好，单跑尚未确认非劣，CMMA 完整输入准确率为 32.21%，旧 UEmo-D1 为 45.71%。 | [蒸馏方法](UEMO_STUDENT_DISTILLATION.md) · [五组消融](UEMO_STUDENT_DISTILLATION.md#ch-sims-v2-五组消融) · [回退与跨域结果](UEMO_STUDENT_DISTILLATION.md#回退预算与跨域检验) |
| 轻量直出＋原教师回退 | 历史候选。CH-SIMS v2 官方完整输入回放直出 37/1,034，缺失输入均走教师。直出和教师在这些片段的标签一致，仍需同口径原片计时验证实际加速。 | [门控方案](LIGHT_TEACHER_GATE.md) · [回放结果](LIGHT_TEACHER_GATE.md#历史预测回放) · [计时协议](LIGHT_TEACHER_GATE.md#真实耗时) |

## 本轮实验未通过

| 算法或实验 | 未达成的验证目标 | 文档及结果 |
| --- | --- | --- |
| 浅层平衡 v3 | 144 段合并 Macro-F1 为 .5895，高于固定 v1 的 .5296，准确率 67.36% 低于 v1 的 70.83%，未同时改善两项指标。 | [方案和分析](CHSIMS_BALANCED.md) · [三代同片结果](CHSIMS_BALANCED.md#同一组原片的三代对照) |
| 浅层冲突门控 v4 | 192 段的 Macro-F1 为 .6311，高于固定 v1 的 .5793，准确率 68.75% 低于 v1 的 70.83%。关闭文字降权后，整段类别未改变。 | [方案和分析](CHSIMS_CONFLICT_GATE.md) · [同片结果](CHSIMS_CONFLICT_GATE.md#原-144-段和新-48-段的实测) · [降权反事实](CHSIMS_CONFLICT_GATE.md#冲突时实际信了哪一路) |
| 条件门控、缺文本回退、全局及逐条件调权、逐条件专用头 | 在历史 Light-MER 双分支回放中没有获得稳定优势。门控的出袋 Macro-F1 为 .5170，低于该回放的等权 .5243。逐条件权重的嵌套值 .5196，低于等权 .5220。 | [门控报告](CHSIMS_FUSION_REPORT.md#六实验四条件融合门控失败) · [门控结果](results/conditional-fusion-oof-baselines.json) · [路由结果](results/per-condition-oof-vs-lm.json) · [权重与专用头结果](results/best-fusion-design.json) |
| 合并数据与 LM-v2 分类头 | 重新训练的版本在缺文本时退步。隔离实验显示去掉 `fused` 块与主要退步相关。 | [隔离实验](CHSIMS_FUSION_REPORT.md#四实验二隔离数据效应与架构效应) · [隔离结果](results/fusion-data-vs-architecture.json) |
| Qwen 隐状态头与三路凸组合 | 早期复用的隐状态可能包含被遮蔽的文字，三路组合第一次选权还有训练内预测混入。按条件提取的缺文本复验未超过对照。 | [条件对齐](CHSIMS_FUSION_REPORT.md#56-条件对齐提取与文字泄漏) · [缺文本复验](results/hidden-notext-matched.json) · [三路组合记录](results/best-fusion-design.json) |
| UEmo-D1 的证据配对加权与多模型路由 | 配对加权没有超过完整教师蒸馏。多模型证据路由在同域有收益，在未见来源及部分 CMMA 组未复现。 | [配对蒸馏消融](UEMO_STUDENT_DISTILLATION.md#ch-sims-v2-五组消融) · [证据路由文档](UEMO_EVIDENCE_ROUTING.md) · [同预算对照](UEMO_EVIDENCE_ROUTING.md#相同三路配额的主对照) |
| 千问＋UEmo-D1 保守改判 | 独立 CH-SIMS 完整输入回放总体略升，中性召回从 66.67% 降到 41.67%，未通过发布验收。 | [联合验证](CHSIMS_QWEN_UEMO_NEUTRAL_REVIEW.md) · [真实收到先验的对照](CHSIMS_QWEN_UEMO_NEUTRAL_REVIEW.md#千问已实际收到-uemo-d1-先验的-ch-sims-对照) |
| 缺文本时序复核、说话人确认与定向冲突复核 | MER2023 缺文本时，上一版时序准确率 64.48%，中性召回 82.50%。时序＋冲突复核为 63.99% 和 85.00%，仍低于固定保护的 87.50% 中性召回。LR-ASD 校准版在本组未触发改判。 | [MER2023 分条件对照](PROJECT_OPERATIONS_ZH.md#mer2023-的主要同片结果) · [时序与说话人结果](PROJECT_OPERATIONS_ZH.md#各轮尝试带来的信息) |
| 音画冲突收益估计与双单模态专家 | 激进的缺文本冲突校准取得更高准确率，但中性召回降到 52.50%。声音和表情专家的单模态指标均有改善，双专家融合未保住固定保护的中性召回。 | [实验与训练说明](PROJECT_OPERATIONS_ZH.md#5-训练拟合和复验的程序) · [分支结果](PROJECT_OPERATIONS_ZH.md#各轮尝试带来的信息) |

CH-SIMS／CMMA 的 400 行来自 100 段片段的四条件回放。MER2023 的每个条件都有 411 段。比较方案时保留各自的样本范围、输入条件和聚合方式。
