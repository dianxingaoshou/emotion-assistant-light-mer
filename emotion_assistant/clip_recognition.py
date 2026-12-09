"""Chinese short-clip polarity, used as a prediction rather than a generated review."""

from pathlib import Path

from .chinese_affect import HAN
from .clip_inputs import clip_inputs
from .desktop_teacher import LIGHT_MER_GUARDED_ROUTE, LIGHT_MER_MODEL, MODEL as TEACHER_POLICY
from .local_media import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, MediaCancelled, analyze_media
from .models import ModelHub
from .semantic_review import POLARITY


def analyze_foundation_media(path, *, model_dir, on_sample, cancelled, transcribe=False,
                             strategy=None, on_status=None, model_hub=None, adaptive=False,
                             teacher=False, cascade=False, review_mode="baseline", light_mer=False, combined=False):
    suffix = Path(path).suffix.lower()
    if light_mer and suffix in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        from .desktop_teacher import analyze_light_mer_media

        options = {"combined": True} if combined else {}
        prediction = analyze_light_mer_media(path, transcribe=transcribe, cancelled=cancelled, on_status=on_status,
                                             **options)
        if cancelled():
            raise MediaCancelled("已取消文件检测。")
        return {
            "kind": prediction.get("kind") or ("audio" if suffix in AUDIO_EXTENSIONS else "video"),
            "duration_s": prediction.get("duration_s"),
            "foundation_clip": {**prediction, "route": LIGHT_MER_GUARDED_ROUTE if combined else "light_mer_only"},
        }
    uemo_candidate = {}
    if cascade:
        from .desktop_teacher import try_fast_teacher_media

        options = {"on_candidate": uemo_candidate.update} if review_mode != "baseline" else {}
        fast = try_fast_teacher_media(path, transcribe=transcribe, cancelled=cancelled, on_status=on_status, **options)
        if cancelled():
            raise MediaCancelled("已取消文件检测。")
        if fast is not None:
            return fast
        if on_status:
            on_status("本段转入有序片段教师，正在提取声画证据…")
    hub = model_hub or ModelHub(model_dir, enable_asr=transcribe)
    result = analyze_media(path, model_dir=model_dir, on_sample=on_sample, cancelled=cancelled,
                           transcribe=transcribe, strategy=strategy, on_status=on_status, model_hub=hub)
    if result["kind"] in ("video", "audio"):
        if teacher or cascade:
            options = {"review_mode": review_mode} if review_mode != "baseline" else {}
            if uemo_candidate:
                options["uemo_candidate"] = uemo_candidate
            result["foundation_clip"] = recognize_teacher_clip(
                path, result, cancelled=cancelled, transcribe=transcribe, on_status=on_status, **options)
            if cascade:
                result["foundation_clip"]["route"] = "teacher_fallback"
        else:
            if on_status:
                on_status("正在用本地融合模型识别中文片段表达…")
            result["foundation_clip"] = recognize_file_clip(
                path, result, model_hub=hub, cancelled=cancelled, transcribe=transcribe, adaptive=adaptive)
    return result


def recognize_teacher_clip(path, result, *, cancelled, transcribe, on_status, review_mode="baseline",
                           uemo_candidate=None):
    from .desktop_teacher import analyze_teacher_media

    duration = (result.get("timeline_coverage") or {}).get("duration_s")
    if duration is None or not 0 < duration <= 30:
        return {"status": "unsupported_duration", "model": TEACHER_POLICY, "label": None, "used_modalities": []}
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    if on_status:
        on_status("正在运行有序片段教师，提取本段原始媒体证据…")
    options = {"review_mode": review_mode} if review_mode != "baseline" else {}
    if uemo_candidate is not None:
        options["uemo_candidate"] = uemo_candidate
    prediction = analyze_teacher_media(
        path, transcribe=transcribe, cancelled=cancelled, on_status=on_status, **options)
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    return {**prediction, "uemo_candidate": uemo_candidate} if uemo_candidate is not None else prediction


def recognize_file_clip(path, result, *, model_hub, cancelled, transcribe, adaptive=False):
    from .foundation_embeddings import clip_audio_embedding

    duration = (result.get("timeline_coverage") or {}).get("duration_s")
    if duration is None or not 0 < duration <= 30:
        return {"status": "unsupported_duration", "label": None, "used_modalities": []}
    inputs = clip_inputs(result)
    text = inputs["text"] if transcribe else ""
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    try:
        speech_vector = clip_audio_embedding(path, model_hub=model_hub, cancelled=cancelled)
    except InterruptedError as exc:
        raise MediaCancelled("已取消文件检测。") from exc
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    prediction = recognize_cues(text, audio=inputs["audio"], visual=inputs["visual"],
                                speech_vector=speech_vector, adaptive=adaptive)
    if cancelled():
        raise MediaCancelled("已取消文件检测。")
    return prediction


def recognize_cues(text, *, audio=None, visual=None, speech_vector=None, adaptive=False):
    from .foundation_embeddings import embed_text
    from .foundation_fusion import predict_foundation_clip

    text_vector = embed_text(text) if text and HAN.search(text) else None
    return predict_foundation_clip(text, audio=audio, visual=visual,
                                   embedding=text_vector, audio_embedding=speech_vector, adaptive=adaptive)


def format_clip_result(result):
    if not result:
        return ""
    if result.get("model") == LIGHT_MER_MODEL:
        return _format_light_mer_result(result)
    if result.get("model") == "uemo-d1":
        label = POLARITY[result["label"]]
        scores = result["scores"]
        distribution = "　".join(f"{POLARITY[key]} {scores[key]:.1%}" for key in ("negative", "neutral", "positive"))
        return f"UEmo-D1 整段识别　{label}\n模型分数　{distribution}"
    if result.get("model") == TEACHER_POLICY:
        return _format_teacher_result(result)
    if result["status"] == "unsupported_duration":
        return "中文短片融合适用于时长明确的 30 秒以内片段。"
    if result["status"] == "head_unavailable":
        return "中文短片融合分类器未能加载，请检查项目自带的模型文件。"
    if result["status"] == "service_error":
        return "本次中文融合识别未能完成。"
    label = POLARITY.get(result.get("label"))
    if not label or result.get("label") == "unknown":
        return "中文短片表达倾向　暂缓判断：缺少可用的输入线索。"
    names = {"text": "文字", "audio": "声音", "visual": "表情"}
    sources = "、".join(names.get(key, key) for key in result["used_modalities"])
    details = []
    if "text" in result["used_modalities"]:
        details.append("千问语义向量" if result["foundation_used"] else "本地字符特征")
    if result["audio_embedding_used"]:
        details.append("预训练语音向量")
    method = " · ".join(details) or "可用声画分数"
    scores = result["scores"]
    distribution = "　".join(f"{POLARITY[k]} {scores[k]:.1%}" for k in ("negative", "neutral", "positive"))
    lines = [f"中文短片表达倾向　{label}", f"模型分数　{distribution}", f"参与识别：{sources}　|　{method}"]
    experts = result.get("experts", {})
    titles = {"text": "文字", "audio_embedding": "语音向量", "audio_scores": "声学分数", "visual_scores": "表情"}
    if experts and result.get("version") == "chsims-adaptive-v2":
        lines.append("本段融合权重　" + "　".join(f"{titles[k]} {e['weight']:.1%}" for k, e in experts.items()))
        changes = [f"{titles[k]} {POLARITY[e['raw_label']]}→{POLARITY[e['label']]}"
                   for k, e in experts.items() if e.get("raw_label") in POLARITY and e["raw_label"] != e["label"]]
        if changes:
            lines.append("类别校准　" + "　".join(changes))
    if len({e["label"] for e in experts.values()}) > 1:
        votes = "、".join(f"{titles[k]}偏{POLARITY[e['label']]}" for k, e in experts.items())
        first, second, _ = sorted(scores.values(), reverse=True)
        lines.append(f"线索有分歧：{votes}。前两类相差 {(first - second) * 100:.2f} 个百分点。")
    return "\n".join(lines)


def _format_light_mer_result(result):
    combined = result.get("route") == LIGHT_MER_GUARDED_ROUTE
    heading = "Light-MER＋旧教师＋固定中性保护" if combined else "Light-MER Stage 2"
    if result.get("status") != "ok":
        reasons = [reason for reason in result.get("reasons", ()) if isinstance(reason, str) and reason]
        return "\n".join((heading, *(reasons or ["暂缓判断 · 当前线索不足。"])))
    scores = result["scores"]
    distribution = "　".join(f"{POLARITY[key]} {scores[key]:.1%}" for key in ("negative", "neutral", "positive"))
    names = {"text": "文字", "audio": "声音", "visual": "画面"}
    used = "、".join(names[key] for key in result["used_modalities"] if key in names)
    lines = [f"{heading}　{POLARITY[result['label']]}", f"类别分数　{distribution}"]
    if used:
        lines.append(f"参与识别　{used}")
    if combined:
        fusion = result.get("fusion") or {}
        if fusion.get("teacher_used"):
            lines.append("旧教师已参与等权融合")
        else:
            lines.extend(result.get("reasons") or ["使用轻量侧判断"])
    review = result.get("review") or {}
    if review.get("accepted"):
        lines.append("本地 Qwen2.5-Omni-3B 已复核")
    elif review.get("status") == "timeout":
        lines.append("千问复核超时，已保留初判")
    return "\n".join(lines)


def _format_teacher_result(result):
    heading = "有序片段教师 · Qwen2.5-Omni 3B"
    status = result["status"]
    messages = {
        "unsupported_duration": "请选择时长明确且不超过 30 秒的片段。",
        "unavailable": "教师运行环境或所需模型未准备好。请查看项目说明中的研究教师准备步骤。",
        "error": "教师识别未完成，请查看运行环境和文件格式。",
        "insufficient_evidence": "暂缓判断 · 没有足够可用的线索。",
    }
    if status in messages:
        reasons = [reason for reason in result.get("reasons", ()) if isinstance(reason, str) and reason]
        return "\n".join((heading, messages[status], *reasons))
    label, scores = result.get("label"), result.get("scores")
    if label not in ("negative", "neutral", "positive") or not scores:
        return f"{heading}\n暂缓判断 · 没有足够可用的线索。"
    names = {"text": "文字", "audio": "声音", "visual": "画面"}
    used = "、".join(names[key] for key in result.get("used_modalities", ()) if key in names)
    distribution = "　".join(f"{POLARITY[key]} {scores[key]:.1%}" for key in ("negative", "neutral", "positive"))
    lines = [f"{heading}　{POLARITY[label]}", f"模型分数　{distribution}"]
    prior = result.get("uemo_candidate")
    if prior:
        initial = POLARITY[prior["label"]]
        initial_scores = "　".join(f"{POLARITY[key]} {prior['scores'][key]:.1%}"
                                   for key in ("negative", "neutral", "positive"))
        lines.append(f"UEmo-D1 初判　{initial} · {initial_scores}")
    if used:
        lines.append(f"参与识别：{used}")
    review = result.get("model_review")
    if review:
        if review.get("uemo_prior_sent"):
            lines.append("千问复核输入　UEmo-D1 初判＋教师证据")
        if review.get("window_skipped"):
            lines.append("回看评估　保留千问首轮建议")
        candidate = POLARITY.get(review.get("candidate"))
        if candidate:
            action = "已采纳" if review["applied"] else "供核对"
            original = POLARITY.get(review.get("baseline_label"))
            decision = f"{original} → {candidate}" if review["applied"] and original else candidate
            lines.append(f"千问协同复核　{decision} · {action}")
        else:
            state = {"not_triggered": "线索未触发复核", "ok": "沿用教师判断"}.get(
                review["status"], "本次复核未完成")
            lines.append(f"千问协同复核　{state}")
        window = review.get("window")
        if window and review.get("recheck_model"):
            action = "回听时段" if window.get("modality") == "audio" else "回看时段"
            lines.append(f"{action}　{window['start']:.2f}–{window['end']:.2f} 秒 · {review['recheck_model']}")
        for field, title in (("support", "支持线索"), ("counter", "相反线索"), ("disagreement", "分歧线索")):
            hints = [f"{names[cue['modality']]} · {cue['model']} · {POLARITY[cue['label']]}"
                     for cue in review.get(field, ())]
            if hints:
                lines.append(f"{title}　" + "、".join(hints))
    return "\n".join(lines)
