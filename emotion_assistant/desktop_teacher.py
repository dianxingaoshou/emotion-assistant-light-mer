"""Run the released researcher teacher outside the desktop's event loop."""

import atexit
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
import threading
import time

from .paths import ROOT, RUNTIME
from .light_mer_legacy_fusion import VERSION as LEGACY_FUSION_VERSION, combine, protect_neutral
from .light_mer_paths import LIGHT_MER_ASSETS
from .light_mer_resident import LightMERResident


MODEL = "cmma_segment_supervised"
LIGHT_MER_MODEL = "light-mer-stage2"
LIGHT_MER_GUARDED_ROUTE = "light_mer_legacy_guarded"
LEGACY_MODEL = "legacy-omni-frozen-fusion"
SCORE_LABELS = ("negative", "neutral", "positive")
TEACHER_WORKER = ROOT / "scripts" / "desktop_teacher_runtime.py"
LIGHT_MER_WORKER = ROOT / "scripts" / "desktop_light_mer_guarded_runtime.py"
FIXED_FUSION = {"version": LEGACY_FUSION_VERSION, "pooled_weight": .5}
NEUTRAL_GUARD_STRENGTH = .5
NET_BENEFIT_REVIEW = "light-mer-qwen-net-benefit-v1"
THRESHOLD_REVIEW = "light-mer-qwen-threshold-v1"
DEBIAS_REVIEW = "light-mer-qwen-debias-v2"
_RUNNING_MODEL = threading.Lock()
_LIGHT_MER_PROCESS = None
_OMNI_REVIEWER = None
_REVIEW_RATE = {}


def close_light_mer_workers():
    global _LIGHT_MER_PROCESS, _OMNI_REVIEWER
    for worker in (_LIGHT_MER_PROCESS, _OMNI_REVIEWER):
        if worker is not None:
            worker.close()
    _LIGHT_MER_PROCESS = _OMNI_REVIEWER = None
    _REVIEW_RATE.clear()


atexit.register(close_light_mer_workers)


def _resident_light_mer(python):
    global _LIGHT_MER_PROCESS
    mode = os.environ.get("EMOTION_LIGHT_MER_SUBTITLES", "parallel")
    if mode not in {"full", "parallel"}:
        raise ValueError("Invalid desktop subtitle mode")
    runtime, _ = _runtime()
    command = (str(python), "-u", "-X", "utf8", "-m", "scripts.desktop_light_mer_guarded_runtime", "--serve",
               "--assets", str(LIGHT_MER_ASSETS), "--subtitle-mode", mode, "--teacher-runtime", str(runtime))
    if _LIGHT_MER_PROCESS is None or _LIGHT_MER_PROCESS.command != command:
        if _LIGHT_MER_PROCESS is not None:
            _LIGHT_MER_PROCESS.close()
        _LIGHT_MER_PROCESS = LightMERResident(command, cwd=ROOT)
    return _LIGHT_MER_PROCESS


def _review_policy():
    location = os.environ.get("EMOTION_LIGHT_MER_REVIEW_POLICY")
    if not location:
        return None
    try:
        policy = json.loads(Path(location).read_text(encoding="utf-8-sig"))
        if not isinstance(policy, dict):
            return None
        budget = float(policy.get("budget_seconds", 1.2))
        version = policy.get("version")
        if version in (THRESHOLD_REVIEW, DEBIAS_REVIEW):
            if any(not isinstance(policy.get(section, {}), dict) for section in ("trigger", "override")):
                return None
            _progressive_cutoff(policy)
        if version == DEBIAS_REVIEW:
            for name in ("priors_by_condition", "min_uncertainty_by_condition"):
                if not isinstance(policy.get(name), dict):
                    return None
        if version in (NET_BENEFIT_REVIEW, THRESHOLD_REVIEW, DEBIAS_REVIEW) and 0 < budget <= 5:
            return policy, budget
    except (OSError, TypeError, ValueError):
        pass
    return None


def _progressive_cutoff(policy):
    if policy.get("version") != THRESHOLD_REVIEW:
        return None
    value = policy.get("trigger", {}).get("min_progressive_disagreement")
    if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
        raise ValueError("Invalid Light-MER progressive disagreement cutoff")
    return value


def _progressive_disagreement(initial):
    label = initial.get("label")
    return int(label in SCORE_LABELS and any(
        view.get("label") in SCORE_LABELS and view["label"] != label
        for view in (initial.get("progressive_views") or ()) if isinstance(view, dict)
    ))


def _qwen_reviewer():
    global _OMNI_REVIEWER
    from .omni_reviewer import OmniReviewer

    if _OMNI_REVIEWER is None:
        _OMNI_REVIEWER = OmniReviewer()
    _OMNI_REVIEWER.start()
    return _OMNI_REVIEWER


def _refine_prediction(initial, reply, policy=None, condition="complete"):
    predictions = dict(initial)
    status = reply.get("status", "error")
    label = reply.get("label")
    seen = set(reply.get("seen", []))
    version = policy.get("version") if policy is not None else None
    if version == DEBIAS_REVIEW:
        from .light_mer_thresholds import accept_debiased_override, debias_review

        priors = policy["priors_by_condition"].get(condition)
        revised = debias_review(reply, priors, policy["strength"], policy["max_log_shift"]) if priors else reply
        eligible = bool(priors) and accept_debiased_override(initial, reply, revised, policy)
        reply = revised
        label = reply.get("label")
        status = reply.get("status", status)
    elif version == THRESHOLD_REVIEW:
        from .light_mer_thresholds import review_override_allowed

        eligible = review_override_allowed(initial, reply, policy)
    else:
        eligible = status == "ok" and label in SCORE_LABELS and bool(seen) and seen <= set(
            initial.get("used_modalities", ()))
    accepted = False
    if eligible:
        scores = {key: reply["scores"][key] for key in SCORE_LABELS}
        total = sum(scores.values())
        if total > 0 and max(SCORE_LABELS, key=scores.__getitem__) == label:
            predictions.update(status="ok", label=label, scores={key: value / total for key, value in scores.items()})
            accepted = True
    predictions["review"] = {"status": status, "accepted": accepted,
                             "initial_label": initial.get("label"), "seconds": reply.get("seconds", 0.0)}
    return predictions


def _should_review(initial, file, condition, policy):
    fraction = float(policy.get("budget_fraction", .25))
    if not 0 < fraction <= 1:
        return False
    budget_key = (policy.get("version"), condition, fraction)
    credit = min(2.0, _REVIEW_RATE.get(budget_key, 1.0 - fraction) + fraction)
    _REVIEW_RATE[budget_key] = credit
    if credit < 1:
        return False
    version = policy.get("version")
    if version == DEBIAS_REVIEW:
        from .light_mer_thresholds import trigger_features

        observed = trigger_features(initial)
        threshold = policy["min_uncertainty_by_condition"].get(condition)
        value = 1.0 if observed["refused"] else observed["uncertainty"]
        eligible = (bool(observed["evidence"]) and condition in policy["priors_by_condition"] and value is not None
                    and type(threshold) in (int, float) and 0 <= threshold <= 1 and value >= threshold)
    elif version == THRESHOLD_REVIEW:
        from .light_mer_thresholds import should_review, trigger_features

        cutoff = _progressive_cutoff(policy)
        eligible = should_review(initial, policy) or (
            cutoff is not None and initial.get("status") == "ok" and initial.get("label") in SCORE_LABELS
            and bool(trigger_features(initial)["evidence"]) and _progressive_disagreement(initial) >= cutoff
        )
    else:
        from .light_mer_review_policy import recommend_review
        from scripts.light_mer_quality import review_audio_signals

        eligible, _ = recommend_review(policy, initial, condition, review_audio_signals(file))
    if eligible:
        _REVIEW_RATE[budget_key] = credit - 1
    return eligible


def _uemo_runtime():
    try:
        from . import uemo_desktop
    except ImportError:
        return None
    return uemo_desktop


def try_fast_teacher_media(path, *, transcribe, cancelled, on_status=None, on_candidate=None):
    """Return a complete UEmo result or release the GPU before teacher fallback."""
    fast = _uemo_runtime() if transcribe else None
    if fast is None or cancelled():
        return None
    while not _RUNNING_MODEL.acquire(timeout=.15):
        if cancelled():
            return None
    try:
        if cancelled():
            return None
        if on_status is not None:
            on_status("正在用 UEmo-D1 识别整段表达…")
        options = {"on_candidate": on_candidate} if on_candidate is not None else {}
        return fast.try_uemo_media(path, cancelled=cancelled, **options)
    finally:
        _RUNNING_MODEL.release()


def _status(state, reason, *, model=MODEL, **extra):
    return {"model": model, "version": model, "status": state, "label": None, "scores": None,
            "used_modalities": [], "reasons": [reason], **extra}


def _runtime():
    runtime = Path(os.environ.get("EMOTION_TEACHER_CACHE", RUNTIME / "chsims-teacher")).resolve()
    default = runtime / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return runtime, Path(os.environ.get("EMOTION_TEACHER_PYTHON", default)).resolve()


def _normalize(result, *, model=MODEL):
    if not isinstance(result, dict) or result.get("model") != model:
        raise ValueError("Unexpected recognition model release identity")
    state = result.get("status") or ("ok" if result.get("label") in SCORE_LABELS else "insufficient_evidence")
    if state not in ("ok", "insufficient_evidence", "unavailable", "error", "unsupported_duration"):
        raise ValueError("Unknown recognition status")
    if state == "ok":
        scores = result["scores"]
        if (not isinstance(scores, dict) or set(scores) != set(SCORE_LABELS)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in scores.values())
                or not math.isclose(sum(scores.values()), 1., abs_tol=1e-6)
                or max(SCORE_LABELS, key=scores.__getitem__) != result.get("label")):
            raise ValueError("Invalid recognition scores or label")
    else:
        result = {**result, "label": None, "scores": None}
    reasons = result.get("reasons", [])
    if isinstance(reasons, str):
        reasons = [reasons]
    used = result.get("used_modalities", result.get("evidence", []))
    return {**result, "used_modalities": used, "version": model, "status": state, "reasons": reasons}


def _terminate_worker(process):
    if os.name == "nt":
        try:
            subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            pass
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _run_worker(command, output, cancelled, *, background=False, model=MODEL):
    started = time.monotonic()
    deadline = started + 600
    title = "Light-MER" if model == LIGHT_MER_MODEL else "研究教师"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if background:
        flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    with TemporaryFile() as log:
        with subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                              creationflags=flags) as process:
            while process.poll() is None:
                if cancelled() or time.monotonic() >= deadline:
                    _terminate_worker(process)
                    return _status("error", f"已取消 {title} 分析。" if cancelled() else f"{title} 分析超时。",
                                   model=model)
                time.sleep(.10)
            if cancelled():
                return _status("error", f"已取消 {title} 分析。", model=model)
            if output.is_file():
                result = _normalize(json.loads(output.read_text(encoding="utf-8-sig")), model=model)
                if model == LIGHT_MER_MODEL:
                    result["timing"] = {**result.get("timing", {}), "total_s": time.monotonic() - started}
                return result
            return _status("unavailable", f"{title} 进程退出，未返回结果（退出码 {process.returncode}）。",
                           model=model)


def _frozen_light_head(initial):
    source = initial.get("head_prediction")
    if not isinstance(source, dict) or source.get("status") != "ok":
        return None
    try:
        result = _normalize({**source, "model": LIGHT_MER_MODEL,
                             "used_modalities": initial["used_modalities"]}, model=LIGHT_MER_MODEL)
        return {key: result[key] for key in ("label", "scores", "status", "used_modalities")}
    except (KeyError, TypeError, ValueError):
        return None


def _guarded_light_prediction(initial, head, legacy, condition):
    """Apply the same fixed half-weight fusion and neutral protection as the paired experiment."""
    original = {key: initial[key] for key in ("label", "scores", "status", "used_modalities")}
    primary = head or original
    legacy = legacy or {"status": "unavailable"}
    fused = combine(primary, legacy, condition, FIXED_FUSION)
    guarded = protect_neutral(fused, original, primary, NEUTRAL_GUARD_STRENGTH)
    teacher_used = guarded["fusion_status"] == "blended"
    reasons = list(initial["reasons"])
    if initial["status"] == "ok" and not teacher_used:
        reasons.append("冻结三分类头不可用，已保留单 Light-MER 判断。" if head is None else
                       "旧教师未提供可融合的结果，已保留轻量侧判断。")
    return {**initial, **guarded, "route": LIGHT_MER_GUARDED_ROUTE,
            "evidence": guarded["used_modalities"], "reasons": reasons,
            "fusion": {"profile": "fixed_legacy_neutral_guard", "head_status": "ok" if head else "unavailable",
                       "teacher_status": legacy["status"], "teacher_used": teacher_used,
                       "neutral_protection_applied": guarded["scores"] != fused["scores"],
                       "light_label": original["label"], "head_label": head["label"] if head else None,
                       "teacher_label": legacy.get("label"), "teacher_timing": legacy.get("timing")}}


def _analyze_legacy_for_light(worker, request, initial, deadline, cancelled, on_status):
    if initial["status"] != "ok" or cancelled():
        return None
    if on_status:
        on_status("正在用旧教师复核，并应用固定中性保护…")
    try:
        legacy = worker.infer(
            {"operation": "legacy", "media": request["media"], "condition": request["condition"],
             "transcript": (initial.get("transcript") or "") if request["condition"] != "no_text" else None},
            deadline=deadline, cancelled=cancelled,
        )
        return _normalize(legacy, model=LEGACY_MODEL) if legacy is not None else None
    except (KeyError, OSError, TypeError, ValueError):
        return None


def analyze_light_mer_media(path, *, transcribe=True, cancelled=None, on_status=None, transcript_file=None,
                            background=False, combined=False):
    """Run direct Light-MER or the fixed Light-MER and legacy teacher combination."""
    cancelled = cancelled if cancelled is not None else lambda: False
    if cancelled():
        return _status("error", "已取消 Light-MER 分析。", model=LIGHT_MER_MODEL)
    _, python = _runtime()
    if not LIGHT_MER_WORKER.is_file() or not python.is_file() or not (LIGHT_MER_ASSETS / "manifest.json").is_file():
        return _status("unavailable", "Light-MER 的运行环境或官方权重尚未准备好。", model=LIGHT_MER_MODEL)
    media = Path(path).resolve()
    if not media.is_file():
        return _status("error", "待分析的文件不可读取。", model=LIGHT_MER_MODEL)
    if on_status:
        on_status("正在用 Light-MER 识别片段表达…")
    while not _RUNNING_MODEL.acquire(timeout=.15):
        if cancelled():
            return _status("error", "已取消 Light-MER 分析。", model=LIGHT_MER_MODEL)
    try:
        if cancelled():
            return _status("error", "已取消 Light-MER 分析。", model=LIGHT_MER_MODEL)
        temp = RUNTIME / "tmp"
        temp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="light-mer-result-", dir=temp, ignore_cleanup_errors=True) as folder:
            started = time.monotonic()
            condition = "complete" if transcribe else "no_text"
            request = {"media": str(media), "condition": condition}
            if transcribe and transcript_file is not None:
                request["transcript"] = str(Path(transcript_file).resolve())
            review_config = None if combined else _review_policy()
            reviewer = None
            evidence = Path(folder) / "evidence.npz"
            if review_config is not None:
                policy, _ = review_config
                try:
                    reviewer = _qwen_reviewer()
                except (ImportError, OSError, TypeError, ValueError, RuntimeError):
                    pass
                if reviewer is not None:
                    request["evidence_output"] = str(evidence)
                    if (_progressive_cutoff(policy) or 0) > 0:
                        request["probe_views"] = True
            if combined:
                request["guarded_head"] = True
            worker = _resident_light_mer(python)
            deadline = started + 600
            result = worker.infer(request, deadline=deadline, cancelled=cancelled)
            if result is None:
                return _status("error", "已取消 Light-MER 分析。" if cancelled() else "Light-MER 分析超时。",
                               model=LIGHT_MER_MODEL)
            result = _normalize(result, model=LIGHT_MER_MODEL)
            if combined:
                head = _frozen_light_head(result)
                legacy = (_analyze_legacy_for_light(worker, request, result, deadline, cancelled, on_status)
                          if head is not None else None)
                result = _guarded_light_prediction(result, head, legacy, condition)
            if reviewer is not None and evidence.is_file():
                policy, budget = review_config
                try:
                    reviews_refusal = policy.get("version") in (THRESHOLD_REVIEW, DEBIAS_REVIEW)
                    if (result["status"] == "ok" or reviews_refusal) and _should_review(
                        result, evidence, condition, policy,
                    ):
                        if on_status:
                            on_status("正在用本地千问复核，超时会保留初判…")
                        reply = reviewer.review(evidence, deadline=time.monotonic() + budget, cancelled=cancelled)
                        result = _refine_prediction(result, reply, policy, condition)
                except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError):
                    result = _refine_prediction(result, {"status": "error"}, policy, condition)
            if cancelled():
                return _status("error", "已取消 Light-MER 分析。", model=LIGHT_MER_MODEL)
            result["timing"] = {**result.get("timing", {}), "total_s": time.monotonic() - started}
            return result
    except (OSError, TypeError, KeyError, ValueError):
        return _status("error", "Light-MER 运行或读取结果失败。", model=LIGHT_MER_MODEL)
    finally:
        _RUNNING_MODEL.release()


def analyze_teacher_media(path, *, transcribe=True, cancelled=None, on_status=None, transcript_file=None,
                          background=False, review_mode="baseline", uemo_candidate=None):
    """Analyze raw media with the same frozen teacher; preserve the transcription choice."""
    cancelled = cancelled if cancelled is not None else lambda: False
    if cancelled():
        return _status("error", "已取消研究教师分析。")
    runtime, python = _runtime()
    if not TEACHER_WORKER.is_file() or not python.is_file():
        return _status("unavailable", "研究教师运行环境尚未准备。请按模型说明配置 CUDA Python 和研究缓存。")
    media = Path(path).resolve()
    if not media.is_file():
        return _status("error", "待分析的文件不可读取。")

    if on_status is not None:
        on_status("正在准备研究教师的本地推理。")
    while not _RUNNING_MODEL.acquire(timeout=.15):
        if cancelled():
            return _status("error", "已取消研究教师分析。")
    try:
        if cancelled():
            return _status("error", "已取消研究教师分析。")
        close_light_mer_workers()
        fast = _uemo_runtime()
        if fast is not None:
            fast.WORKER.close()
        temp = RUNTIME / "tmp"
        temp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="teacher-result-", dir=temp) as folder:
            output = Path(folder) / "result.json"
            command = [str(python), "-X", "utf8", str(TEACHER_WORKER), "--media", str(media),
                       "--runtime", str(runtime), "--output", str(output)]
            if review_mode != "baseline":
                command.extend(("--review-mode", review_mode))
                if uemo_candidate is not None:
                    from .teacher_model_review import uemo_reference

                    prior = uemo_reference(uemo_candidate)
                    if prior is not None:
                        prior_path = output.with_name("uemo-candidate.json")
                        prior_path.write_text(json.dumps(prior), encoding="utf-8")
                        command.extend(("--uemo-candidate", str(prior_path)))
            if not transcribe:
                command.extend(("--condition", "no_text"))
            elif transcript_file is not None:
                command.extend(("--transcript", str(Path(transcript_file).resolve())))
            return _run_worker(command, output, cancelled, background=background)
    except (OSError, ValueError, KeyError, TypeError):
        return _status("error", "研究教师启动或读取结果失败。请核对本机研究环境。")
    finally:
        _RUNNING_MODEL.release()


def write_live_media(path, clip):
    """Preserve camera timestamps and PCM in a temporary lossless container."""
    import av
    import numpy as np

    packets = []
    with av.open(str(path), mode="w", format="matroska") as target:
        video = None
        if clip.frames:
            height, width = clip.frames[0][1].shape[:2]
            video = target.add_stream("ffv1", rate=4)
            video.width, video.height, video.pix_fmt = width, height, "bgr0"
            video.time_base = video.codec_context.time_base = Fraction(1, 1000)
        audio_stream = target.add_stream("pcm_f32le", rate=16000)
        audio_stream.layout = "mono"
        audio_stream.time_base = Fraction(1, 16000)
        if video is not None:
            for stamp, image in clip.frames:
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts, frame.time_base = round((stamp - clip.start) * 1000), Fraction(1, 1000)
                packets.extend(video.encode(frame))
            packets.extend(video.encode())
        for offset in range(0, len(clip.samples), 16000):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(clip.samples[None, offset:offset + 16000]),
                                              format="flt", layout="mono")
            frame.pts, frame.time_base, frame.sample_rate = offset, Fraction(1, 16000), 16000
            packets.extend(audio_stream.encode(frame))
        packets.extend(audio_stream.encode())
        for packet in sorted(packets, key=lambda entry: entry.dts * entry.time_base):
            target.mux(packet)


def analyze_teacher_live(clip, *, cancelled=None):
    """Score one buffered utterance and erase its temporary media."""
    cancel = lambda: clip.revoked.is_set() or (cancelled is not None and cancelled())
    if cancel():
        return _status("error", "本段现场证据已清除。", model=LIGHT_MER_MODEL)
    try:
        temp = RUNTIME / "tmp"
        temp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="teacher-live-", dir=temp) as folder:
            path = Path(folder) / "utterance.mkv"
            write_live_media(path, clip)
            result = analyze_light_mer_media(path, cancelled=cancel, background=True, combined=True)
            if cancel():
                return _status("error", "本段现场证据已清除。", model=LIGHT_MER_MODEL)
            return {**result, "route": LIGHT_MER_GUARDED_ROUTE}
    except (OSError, ValueError, RuntimeError):
        return _status("error", "所选发言的声画片段未能准备好。", model=LIGHT_MER_MODEL)
