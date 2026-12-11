# 桌面情绪线索助手运行、训练与实验说明

> 本文记录工作电脑的实际目录。源码仓库中可直接打开相应的 `scripts/`、`emotion_assistant/` 和 `tests/`。文中指向 `.runtime/` 的模型、原片证据和逐片报告需在本机运行目录查阅。
核对日期 2026-12-09。项目根目录为 `C:\Users\Administrator\Desktop\结课大作业\人工智能`。本文中的相对路径均从项目根目录出发。D 盘的数据路径适用于这台电脑。

## 1. 日常怎么运行

在 Windows 资源管理器里双击 [start.cmd](../start.cmd)。也可以从 PowerShell 启动。

```powershell
Set-Location -LiteralPath 'C:\Users\Administrator\Desktop\结课大作业\人工智能'
.\start.cmd
```

本机的启动脚本会调用 [桌面启动桥接](../.runtime/desktop-teacher-entry.cmd)，从 `.runtime/publish/qwen-review-guard-release/` 加载应用代码，复用项目根目录下的 `.venv/`、`models/`、`data/` 和 `.runtime/`。这是一个单独的 Git worktree，核对时本地分支为 `release/qwen-review-guard`，提交为 `a3418df`。如果启动桥接文件不存在，根目录的 `start.cmd` 会改用根目录源码。运行和改代码前应先看启动实际指向哪一份文件。

| 操作 | 在哪操作 | 实际用途 |
|---|---|---|
| 上传视频或音频 | 「本地文件检测」中选择文件，启用整段识别 | 默认用 Light-MER＋旧教师＋固定中性保护。根据需要勾选本次语音转写 |
| 只运行 Light-MER | 同一页的识别策略下拉框 | 选择「Light-MER 整段识别」，可与默认组合在同一文件上比较 |
| 换用教师做对照 | 同一页的识别策略下拉框 | 可选有序片段教师或教师＋千问协同复核。UEmo-D1 的桌面选项已移除 |
| 分析图片或文字 | 「本地文件检测」导入图片、TXT 或直接输入文字 | 图片走人脸和表情，文字走项目的文本候选与维度估计，可另行发起本地千问复核 |
| 摄像头、麦克风 | 实时会话选择设备、设置采集权限并开始 | 轻量分支持续观察，按时间段对齐观察结果。允许转写并开启片段识别后，已结束的发言可进入有上限的后台队列 |
| 试用反馈闭环 | 模拟会话或实际会话 | 可确认或纠正提示、选择活动并填写前后自评，历史页可导出或删除本地记录 |

环境尚未安装时，从项目根目录执行以下命令。此机已有环境，日常启动可直接用 `start.cmd`。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
.\start.cmd --smoke
.\.venv\Scripts\python.exe scripts/doctor.py
```

`setup.ps1` 负责建立桌面 Python 环境、安装依赖和准备默认声画、转写权重。只建环境可使用 `-SkipModels`。`--smoke` 使用内存数据库离屏启动，`doctor.py` 枚举设备。当前机器的离屏启动已通过。

## 2. 桌面接入了什么

桌面已部署入口、未接入的候选和历史验证结果见 [算法总表](ALGORITHM_INVENTORY.md)。

| 路径 | 运行组成 |
|---|---|
| 实时观察 | OpenCV/YuNet 定位人脸，EmotiEffLib 表情分类，Silero VAD 切语音，Emotion2Vec 输出声学线索。允许转写时使用 SenseVoiceSmall。会话按共同时间轴合并有效证据，质量不足时可暂缓 |
| 音视频整段默认策略 | 在独立 CUDA 进程中使用 Light-MER Stage 2、冻结的轻量三分类头和旧教师。用同一段原片和同一份获准使用的转写做等权融合及固定中性保护，输出三类分数以及实际参与的模态。Light-MER 整段入口限制在 60 秒以内 |
| 另选研究教师 | 桌面有序片段教师走独立的 CUDA worker，使用本机 Qwen2.5-Omni-3B 和项目的证据处理。教师协同复核有单独选项 |
| 本地文字复核 | 本机 Ollama 服务地址是 `127.0.0.1:11434`，文字模型配置为 `qwen3:8b`，语义向量模型为 `qwen3-embedding:0.6b`。两者和多模态教师分别加载 |
| 单 Light-MER 的可选复核接口 | `emotion_assistant/desktop_teacher.py` 支持从 `EMOTION_LIGHT_MER_REVIEW_POLICY` 加载符合格式的配置。核对时启动脚本和系统环境没有设置该项。默认组合采用固定保护，教师缺结果时界面提示使用轻量侧判断 |

**实验表中的「旧教师＋固定中性保护」全称为「Light-MER＋旧教师＋固定中性保护」。** 它先等权融合基于冻结 Light-MER 特征的小三分类头和旧教师预测，再在原 Light-MER 或小分类头支持中性时，按 0.5 的强度补回中性分数。桌面默认整段识别和实时会话手动开启的发言复核现已接上这套固定组合。实时观察仍由原有轻量分支持续处理。时序、双专家和后续反事实复核保留在实验目录。[组合常驻 worker](../scripts/desktop_light_mer_guarded_runtime.py)

接入验证使用桌面默认选项导入 MER2023 原片 `sample_00002634.avi`，关闭转写。实际结果确认旧教师参加融合，最终标签和三类分数与归档基准一致。目录迁移后通过了离屏启动和 64 项相关测试。此前还验证了允许转写的组合调用。这些检查覆盖调用链和样本复核，全量表格来自此前锁定的同片实验。

## 3. Light-MER 在哪里，怎么单独用

| 内容 | 本机位置 |
|---|---|
| 官方代码和说明 | [assets/upstream/README.md](../.runtime/light-mer-stage2/assets/upstream/README.md) |
| 官方 Stage 2 权重 | `.runtime/light-mer-stage2/assets/checkpoints/stage2-mgrpo-qwen3-0.6b/checkpoint_005000_grpo.pth`，约 2.31 GB，同目录有 `config.yaml` |
| 三个基础组件 | `.runtime/light-mer-stage2/assets/models/` 下的 `Qwen3-0.6B`、`chinese-hubert-base`、`clip-vit-base-patch16` |
| 资产版本与校验 | [assets/manifest.json](../.runtime/light-mer-stage2/assets/manifest.json) |
| 桌面入口与适配 | [desktop_teacher.py](../emotion_assistant/desktop_teacher.py)、[desktop_light_mer_runtime.py](../scripts/desktop_light_mer_runtime.py)、[light_mer_adapter.py](../scripts/light_mer_adapter.py) |

用桌面时，直接选「Light-MER 整段识别」。想绕开界面，可从项目根目录运行 [run_light_mer.ps1](../scripts/run_light_mer.ps1)。它自动选用独立模型目录和 CUDA 环境，默认在 `reports/` 下面按时间命名生成 JSON。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_light_mer.ps1 `
    -Media 'D:\情感数据2\MER-UniBench\mer2023-dataset-process\video\sample_00002634.avi' `
    -Condition no_text
```

`-Condition` 支持 `complete`、`no_visual`、`no_audio`、`no_text`，也可用 `-Transcript` 提供已有文本，用 `-Output` 指定新的 JSON 路径。文件输出包含标签、三类分数、实际模态、状态和计时。例子已在当前 CUDA 环境跑通，返回中性，实际使用声音和画面。严格复现实验应使用固定样本清单及脚本记录的转写与遮罩。缺音频实验中可以继续使用同片已保留的固定文本，缺文本实验仍可保留音轨。

官方代码包含 Stage 1 SWD-H 蒸馏和 Stage 2 M-GRPO 训练。作者的 `train_stage2_mgrpo.py`、`train_configs/stage2_mgrpo_qwen3_0_6b.yaml`、`scripts/train_stage2_mgrpo.sh` 和 `scripts/eval_stage2_mgrpo.sh` 都在 `assets/upstream/` 下。当前桌面用的是下载好的官方 Stage 2 checkpoint。项目训练的是冻结特征上的小头和复核策略。作者 CH-SIMS v2 报告的 87.72% 是排除中性的正负二分类，本文的 MER2023 结果始终是含中性的三分类。

## 4. 环境、模型和数据放在哪

| 环境 | 本机位置与实测 |
|---|---|
| 桌面、统计、常规测试 | `.venv/Scripts/python.exe`，Python 3.12.6，PyTorch 2.6.0 CPU。依赖见 [requirements-base.txt](../requirements-base.txt)、[requirements-models.txt](../requirements-models.txt)、[requirements-lock.txt](../requirements-lock.txt) |
| Light-MER、Omni 和 GPU 原片实验 | `.runtime/chsims-teacher/venv/Scripts/python.exe`，Python 3.12.6，PyTorch 2.8.0 + CUDA 12.8，CUDA 可用。此机 RTX 5070 Ti，约 16 GiB 显存 |
| 额外本地依赖与缓存 | `.runtime/model-deps/` 为共享模型依赖。`.runtime/chsims-teacher/ocr/` 和 `.runtime/cache/` 分别保存字幕处理依赖和运行缓存。有些原片采集脚本按实验方式从桌面环境补 PyAV、OpenCV 等依赖 |
| Ollama | `.runtime/ollama/` 为本地可执行文件和测试工具，`models/ollama/` 为模型存储。[start_text_review.ps1](../scripts/start_text_review.ps1) |
| 作者流程的云端复跑准备 | `.runtime/light-mer-stage2/cloud-chsims-v2/` 有媒体整理、打包、官方与本地 runner、评分脚本及 Windows 冒烟记录。该目录的单片记录只验证调用链 |

| 模型、权重或产物 | 本机位置 |
|---|---|
| YuNet、EmotiEffLib | `models/visual/face_detection_yunet_2023mar.onnx`、`models/visual/enet_b0_8_best_afew.onnx` |
| Silero、Emotion2Vec、SenseVoice | `models/vad/silero_vad.onnx`、`models/emotion2vec_plus_seed/`、`models/SenseVoiceSmall/`，总清单见 [models/manifest.json](../models/manifest.json) |
| 多模态千问 Qwen2.5-Omni-3B | `.runtime/chsims-teacher/omni-3b/` |
| UEmo-D1 历史资料 | `.runtime/uemo-d1/` 保留配置、实验报告、数据和学生小模型。原 UEmo-D1 的五个权重分片与旧下载分块已清理，执行两次定向清理共释放约 11.24 GiB |
| PDCC-MER、WeMM-Video、MiniCPM-o | `.runtime/uemo-d1/pdcc-mer/official-simsv2/deployment.safetensors`，`.runtime/wemm-video/weights/` 的三个模型分片，以及 `.runtime/chsims-teacher/minicpm-o-4_5/`，各自有实验记录 |
| LR-ASD 说话人确认 | `.runtime/light-mer-stage2/active-speaker-neutral-guard/lr-asd/weight/pretrain_AVA.model`，用于音画同期表情实验 |
| 端侧冻结分类头与旧融合 | `.runtime/light-mer-stage2/frozen-head-study/head.json`、`frozen-head-study/legacy-fusion/profile.json`，缺音频分类头在 `frozen-head-study/no-audio-head/` |
| 新实验的拟合参数 | `temporal-neutral-guard/policy.json`、`active-speaker-neutral-guard/speaker-policy.json`、`av-conflict-guard/*-policy.json`、`dual-modal-experts/dual-expert-policy.json`、`temporal-conflict-recheck/recheck-policy.json`，均在 `.runtime/light-mer-stage2/`。JSON 中存放轻量模型系数、验收规则和输入校验信息 |

| 数据 | 本机来源与用途 |
|---|---|
| CH-SIMS v2 原片和多模态标注 | `D:\情绪数据集\ch-sims2s\ch-simsv2s\Raw` 和同级 `meta.csv`，包含整体、文字、声音、画面的标注及作者划分 |
| MER-UniBench 作者预处理数据 | `D:\情感数据2\MER-UniBench\simsv2-process` 等目录，按作者代码所需格式区分使用 |
| MER2023 Test1 | `D:\情感数据2\MER-UniBench\mer2023-dataset-process\video`。本轮固定 411 段，按效价负、零、正分成 255 负向、40 中性、116 正向。[固定样本清单](../.runtime/light-mer-stage2/mer2023-negative-guard/roster/mer2023-test1.jsonl) |
| CMMA | 原片分布在 `.runtime/chsims-teacher/cmma-*/` 的各采集批次，通过对应实验的 `roster/*.jsonl` 定位媒体和有效样本。历史全量请求中缺原片的记录单列，带原片的对照使用通过媒体核验的样本 |
| 会话数据、缓存和报告 | `data/sessions.sqlite3` 是本机应用数据。`reports/` 保存自检和导出，`.runtime/` 存放工作树、模型缓存、实验配置与结果。体积大的权重、环境和私有会话数据由 Git 忽略 |

## 5. 训练、拟合和复验的程序

多数训练命令在实际启动工作树 `.runtime/publish/qwen-review-guard-release/` 内用 `python -m scripts.<模块>` 执行。读取 CSV、拟合小分类器和统计报告用桌面 Python。原片解码及模型特征采集根据脚本所需使用 CUDA 环境，并遵循对应运行凭据的设备和依赖版本。

| 任务 | 程序与输入 | 结果保存处 |
|---|---|---|
| 自有 Light-MER 三分类头 | 实验目录 `frozen-head-study/train_head.py`、`freeze_head.py`、`expand_training.py`，读取 `train*.jsonl`、`train-features.jsonl` 和开发集 | 同目录 `head.json`、`comparison.json`、`training-size-dev-comparison.json` |
| 缺音频补训 | 实验目录 `frozen-head-study/no_audio_head_train.py`，与 `no_audio_head_capture.py` 等配套 | 同目录 `no-audio-head/`，按训练集、开发集和对照结果保存 |
| UEmo-D1 学生蒸馏 | `scripts/prepare_uemo_student_features.py`、`scripts/chsims_uemo_student_experiment.py`。按完整和缺画面构造样本，比较有监督和软标签蒸馏 | `.runtime/uemo-d1/student/`。[蒸馏配置和复跑命令](UEMO_STUDENT_DISTILLATION.md) |
| 旧教师的早期适配与校准 | 根目录 `scripts/chsims_audio_lora.py`，另有工作树的 `scripts/calibrate_chsims_teacher.py` 和 `scripts/chsims_teacher_segment_supervision.py` | `.runtime/chsims-teacher/` 保存教师、音频适配和校准记录。工作树内 `research/teacher/segment-supervision-v1/` 存版本与监督资料。[阶段适配说明](CHSIMS_OMNI_ADAPTATION.md) |
| 模态贡献与融合 | 工作树内 `scripts/capture_light_mer_modal_contribution.py`、`fit_modal_contribution.py`、`evaluate_modal_contribution.py` | `.runtime/light-mer-stage2/modal-contribution/`，分为名单、采集和拟合等子目录 |
| 冻结时序与说话人对照 | `scripts/capture_temporal_neutral_guard_evidence.py`、`fit_temporal_neutral_guard.py`、`capture_speaker_temporal_evidence.py`、`fit_speaker_temporal_guard.py` | `temporal-neutral-guard/` 和 `active-speaker-neutral-guard/` |
| 三结果冲突融合 | `scripts/fit_av_conflict_guard.py`、`evaluate_av_conflict_guard.py`。拟合区分保住中性、恢复正负、两个候选均错 | `av-conflict-guard/` |
| 声音和表情独立监督专家 | `scripts/capture_dual_expert_chsims.py`、`fit_dual_expert_guard.py`、`evaluate_dual_expert_guard.py`。分别用 `label_A`、`label_V` 训练 | `dual-modal-experts/` 中的抽样清单、特征、`dual-expert-policy.json` 和全量报告 |
| 聚焦上一版时序的反事实复核 | `scripts/fit_temporal_conflict_recheck.py`、`evaluate_temporal_conflict_recheck.py`。冻结旧分数后核对依赖表情的负向覆盖 | `temporal-conflict-recheck/` 中的校准、留出验证和最终报告 |
| 单 Light-MER 的 MER2023 重跑 | `scripts/capture_mer2023_light_mer_only.py`、`evaluate_mer2023_light_mer_only.py`。直接三分类，按固定名单和四个模态条件预测 | `mer2023-negative-guard/light-mer-only-capture/`、`light-mer-comparison-report.json` |

从项目根目录查看实验命令参数时，可先切到实际工作树，并让脚本读取根目录的数据、模型和缓存。下面以双专家和最新时序为例。继续执行前根据脚本帮助指定已有输入、独立验证集和新的输出文件。

```powershell
$project = 'C:\Users\Administrator\Desktop\结课大作业\人工智能'
$env:EMOTION_ASSISTANT_STATE_ROOT = $project
$python = Join-Path $project '.venv\Scripts\python.exe'
Push-Location -LiteralPath (Join-Path $project '.runtime\publish\qwen-review-guard-release')
try {
    & $python -m scripts.fit_dual_expert_guard --help
    & $python -m scripts.evaluate_temporal_conflict_recheck --help
} finally {
    Pop-Location
}
```

推荐复验顺序是校验原片、读取固定条件、按来源拆训练与开发、保存锁定配置，再用同一批正式原片评分。历史标签按负、零、正映射，各条件用同一批样本。使用新增数据时，保留媒体 SHA、原视频来源、标签口径和模型版本，避免同视频片段既参与拟合又参与比较。最新 MER2023 逐片报告是在已核验的原片证据上重评分，新加操作只在缺文本候选中触发。

## 6. 实验结果与结论

### MER2023 的主要同片结果

四条件的中性精确率、召回率和按准确率选型的验收规则见 [MER2023 同片评测](MER2023_EVALUATION_ZH.md)。

每列为准确率／Macro-F1。每个条件 411 段，共 1,644 个片段与条件组合。

| 条件 | 单 Light-MER | 旧教师＋固定中性保护 | 上一版时序 | 时序＋音画冲突复核 |
|---|---:|---:|---:|---:|
| 完整 | 63.99%／57.90% | 66.91%／61.02% | 66.91%／61.02% | 66.91%／61.02% |
| 缺画面 | 46.47%／42.99% | 54.50%／50.63% | 54.50%／50.63% | 54.50%／50.63% |
| 缺音频 | 48.66%／45.20% | 53.77%／50.23% | 53.77%／50.23% | 53.77%／50.23% |
| 缺文本 | 41.61%／44.07% | 57.66%／56.43% | 64.48%／60.73% | 63.99%／60.60% |

| 缺文本方案 | 负向召回 | 中性召回 | 正向召回 |
|---|---:|---:|---:|
| 单 Light-MER | 31.76% | 92.50%（37/40） | 45.69% |
| 旧教师＋固定中性保护 | 52.16% | 87.50%（35/40） | 59.48% |
| 上一版时序 | 62.75% | 82.50%（33/40） | 62.07% |
| 时序＋音画冲突复核 | 61.57% | 85.00%（34/40） | 62.07% |

教师基准的识别收益主要来自少把负向和正向误判为中性。三种缺失输入的准确率和 Macro-F1 配对增益更明确，完整输入的增益较小且配对区间跨零。单 Light-MER 有单独的 Stage 2 条件计时，本组没有统一口径的全部链路耗时对照。[单 Light-MER 同片报告](../.runtime/light-mer-stage2/mer2023-negative-guard/light-mer-comparison-report.json) · [最新时序同片报告](../.runtime/light-mer-stage2/temporal-conflict-recheck/recheck-mer2023-report.json)

### CH-SIMS v2 和 CMMA 的早期原片对照

这次是 108 段独立原片，四种输入共 432 条记录。每格依次为固定中性保护的准确率／Macro-F1／中性召回，每套数据在每个条件下均有 54 段。

| 条件 | CH-SIMS v2 | CMMA |
|---|---:|---:|
| 完整 | 74.07%／74.10%／77.78% | 51.85%／51.06%／50.00% |
| 缺画面 | 64.81%／64.80%／61.11% | 48.15%／47.05%／50.00% |
| 缺音频 | 64.81%／64.94%／66.67% | 38.89%／36.11%／66.67% |
| 缺文本 | 75.93%／75.57%／88.89% | 55.56%／55.67%／61.11% |

跨条件合并准确率 59.26%、Macro-F1 59.30%、中性召回 65.28%。证据质量分流减少了 14 次教师复核，少纠正了 1 段 CMMA 缺画面样本，准确率降至 59.03%。因此 CH-SIMS v2 完整输入的 74.07% 和两套数据跨条件的 59.26% 应分别引用。[432 条原片报告](../.runtime/light-mer-stage2/frozen-head-study/legacy-fusion/risk-router/raw/predictions.report.json)

### 各轮尝试带来的信息

| 尝试 | 核对后的结论 |
|---|---|
| 拆开单 Light-MER、旧教师、等权融合、固定中性保护 | MER2023 缺文本时，等权融合把 49 段真实正负判成中性。加固定保护后增至 157 段。保护救回 16 段真实中性，同时改错原本正确的 75 段负向和 15 段正向。[四阶段拆解](../.runtime/light-mer-stage2/temporal-neutral-guard/four-stage-ablation.json) |
| 原时序复核 | 相对固定保护救回 27 段负向、3 段正向，同时改错 2 段真实中性。说明持续证据能找回正负，也可能放大持续的表情偏差。[时序对照](../.runtime/light-mer-stage2/temporal-neutral-guard/verified-report.json) |
| LR-ASD 确认说话人再重算表情 | 两个典型误例确认了可用说话人轨迹，表情仍三个窗口偏负。校准版在 MER2023 一次也未改判，原因是原拟合的证据系数全为零，进入评分的样本都得到 64.58%，低于 67%。[说话人对照](../.runtime/light-mer-stage2/active-speaker-neutral-guard/comparison-report.json) |
| 按音画冲突估计改判收益 | 偏保中性版缺文本准确率 59.61%、中性召回 85.00%。按平均类别召回选的版本准确率 71.78%、中性召回 52.50%，把 14 段原本判对的中性改错。[冲突模型报告](../.runtime/light-mer-stage2/av-conflict-guard/conflict-balanced-report.json) |
| 两个单模态监督专家 | 420 段训练、108 段来源独立验证，再用 230 段外部资料验证融合。声音专家的单模态 Macro-F1 从 33.85% 到 43.55%，表情专家从 41.59% 到 52.11%。MER2023 融合为 61.31% 准确率、57.78% Macro-F1、72.50% 中性召回。单模态改善没有带来稳定融合。[双专家报告](../.runtime/light-mer-stage2/dual-modal-experts/dual-expert-mer2023-report.json) |
| 保留上一版时序并作定向复核 | 拿掉表情后两例都保住中性，拿掉声音后预测分数不变。新规则救回 02634，03275 仍判负，同时少判对 3 段负向。独立验证和最终目标均未通过。[逐窗误例审计](../.runtime/light-mer-stage2/temporal-conflict-recheck/two-neutrals-audit.json) |

CH-SIMS v2 和 CMMA 的样本构成、场景和难度不同。早期抽样报告中的单条件结果、按完整测试集汇总的结果以及 MER2023 的结果应各用其原分母。项目确定新方案时，同时比较正确中性是否保住、正负召回是否退步、以及准确率和 Macro-F1 的样本配对差值。

## 7. 已完成的功能、困难与缺陷

**已完成。** Windows 桌面能启动，支持照片、音频、视频和输入文字，能在允许采集时处理摄像头和麦克风。声画时间戳、语音分段、证据质量判断、缺模态回退、可选转写和本地大模型复核均有实现。应用支持自主确认和纠正、活动建议、即时反馈、前后和稍后自评、历史导出与删除。

| 难点或缺陷 | 目前证据 |
|---|---|
| 缺文本时容易把中性和语气平静的负向混淆 | 表情偏负、声音偏中性既出现在真实中性，也出现在真实负向。确认说话人只能回答脸和声音是否匹配，当前分类器仍可能对说话人的表情读错 |
| 缺画面和缺音频会影响准确率 | 基准的 MER2023 准确率分别为 54.50% 和 53.77%，低于完整输入的 66.91%。媒体质量差时还可能缺少有效窗口 |
| 多路融合的中性与正负召回互相牵制 | 数据中中性只有 40 段，错一段就差 2.50 个百分点。当前时序方案提升正负后未同时保住固定保护的 87.50% 中性召回 |
| 跨数据集及标注含义转移 | CH-SIMS v2 的 `label_V` 面向整个可见画面，视觉专家只读确认说话人的脸。声音标签也可能受具体语句影响。官方二分类、原始效价三分类和实时心理状态属于不同测量口径 |
| 工程性能和现场验证 | 多模态教师有模型加载和预处理成本，实时队列满时会保留轻量结果。本组 MER2023 比较缺同口径端到端耗时。离屏测试与数据集准确率无法覆盖实际拔插、长时稳定和真人调节效果 |
| 部署与实验容易拿错入口 | 本机桌面由启动桥接指向实验工作树。根目录源码、缓存的远端引用、已部署快照和工作树中的未发布实验文件需要分别识别 |

输出描述可观测的表达线索。用户的真实感受应以本人确认和自评为准。默认不开启转写，实际采集应通过界面明确授权。个人原始输入、数据库和云端凭据不在本说明中列出内容。

## 8. 项目文件索引

| 路径 | 用途 |
|---|---|
| [README.md](../README.md)、[setup.ps1](../setup.ps1)、[start.cmd](../start.cmd) | 项目说明、安装、桌面启动 |
| [emotion_assistant/](../emotion_assistant/) 和 [实际启动的工作树目录](../emotion_assistant/) | `__main__.py` 入口，`ui.py` 界面，`controller.py` 会话控制，`capture.py` 采集，`models.py` 模型管理 |
| [本地媒体处理](../emotion_assistant/local_media.py)、[文件识别路由](../emotion_assistant/clip_recognition.py) | 音视频解码、时段对齐、证据汇总、应用侧选策略 |
| [固定融合](../emotion_assistant/light_mer_legacy_fusion.py)、[新时序复核](../emotion_assistant/temporal_conflict_recheck.py) | 旧基准的分数和保护公式、实验版的条件回退 |
| [scripts/](../scripts/)、[发布工作树脚本](../scripts/) | 安装、自检、模型下载、样本准备、特征采集、拟合、评估和复跑 |
| [tests/](../tests/)、[发布工作树测试](../tests/) | 单测和离屏回归，近期时序实验相关测试通过 60 项 |
| [MODELS.md](MODELS.md)、[ARCHITECTURE.md](ARCHITECTURE.md)、[REGULATION_LOOP.md](REGULATION_LOOP.md)、[PROJECT_PROGRESS.md](PROJECT_PROGRESS.md) | 模型依赖、实时架构、调节流程和课程进展 |
| [docs/results/](results/)、[reports/](../reports/) | 已整理的实验结果以及本机生成的报告 |
| [Light-MER 实验目录](../.runtime/light-mer-stage2/)、[教师实验目录](../.runtime/chsims-teacher/) | 原片清单、版本凭据、模型与配置、逐片预测、对照报告 |

当前 Light-MER 的实际文件位于 `.runtime/light-mer-stage2/`，共享模型依赖位于 `.runtime/model-deps/`。旧的 `.runtime/uemo-d1/light-mer-stage2` 和 `.runtime/uemo-d1/deps` 是 Windows 目录联接，用于兼容历史脚本和报告里的绝对路径，磁盘只有一份实际文件。新桌面 worker 集中从 [light_mer_paths.py](../emotion_assistant/light_mer_paths.py) 读取 Light-MER 的模型、分类头及共享依赖位置。

排查时先确认入口和模式，再查 JSON 输出的模型名、实际输入模态、权重版本和样本分母。复查识别准确率时优先打开对应报告及逐片预测。
