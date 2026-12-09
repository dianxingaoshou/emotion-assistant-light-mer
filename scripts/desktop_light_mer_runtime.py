"""Run the pinned Light-MER Stage 2 model on one local desktop clip."""

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emotion_assistant.paths import MODELS, RUNTIME, STATE_ROOT, configure_environment
from scripts.chsims_samples import write_atomic


MODEL = "light-mer-stage2"
ROUTE = "light_mer_only"
CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
TRANSCRIBE = {"complete", "no_visual"}
DEFAULT_ASSETS = RUNTIME / "uemo-d1/light-mer-stage2/assets"
STAGE_SHA256 = "cc08dc7218ba6674a406f72fb6d97f12f6430046c391648acb56d8d55e429ed7"
STAGE_BYTES = 2309480779


def _metadata(path):
    import av

    with av.open(str(path), options={"protocol_whitelist": "file"}) as source:
        cameras = tuple(stream for stream in source.streams.video
                        if not stream.disposition & getattr(type(stream.disposition), "attached_pic", 0))
        microphones = source.streams.audio
        kind = "video" if cameras else "audio" if microphones else None
        if source.duration is not None:
            duration = source.duration / av.time_base
        else:
            durations = [float(track.duration * track.time_base)
                         for track in (*cameras, *microphones) if track.duration and track.time_base]
            duration = max(durations) if durations else None
    return kind, duration, bool(microphones)


def _verify_assets(assets, checkpoint, upstream_revision):
    path = assets / checkpoint
    receipt = json.loads((assets / "manifest.json").read_text(encoding="utf-8-sig"))
    if (receipt.get("stage_sha256"), receipt.get("stage_bytes"), receipt.get("upstream_revision")) != (
            STAGE_SHA256, STAGE_BYTES, upstream_revision):
        raise ValueError("Unexpected Light-MER release receipt")
    identity = path.stat()
    if identity.st_size != STAGE_BYTES:
        raise ValueError("Incomplete Light-MER Stage 2 weights")
    if receipt.get("stage_mtime_ns") != identity.st_mtime_ns:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != STAGE_SHA256:
                raise ValueError("Light-MER Stage 2 weights changed")
    for name, expected in receipt["configuration_sha256"].items():
        relative = Path(name.replace("\\", "/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid Light-MER configuration path")
        with (assets / relative).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Light-MER configuration changed: {relative}")


def _transcribe(pcm, sample_rate, hub=None):
    from emotion_assistant.models import ModelHub

    hub = hub if hub is not None else ModelHub(MODELS)
    if not hub.load_asr()["asr"]["ready"]:
        return "", "unavailable"
    result = hub.transcribe_audio(pcm, "light-mer-desktop", 0, len(pcm) / sample_rate, asr_allowed=True)
    text = (result.get("text") or "").strip()
    if text:
        return text, "ok"
    reason = result.get("reason", "")
    if reason.startswith(("inference_error", "model_unavailable")):
        return "", "unavailable"
    return "", "no_speech"


class WorkerSession:
    def __init__(self, subtitle_mode="full"):
        self.subtitle_mode = subtitle_mode
        self.model = None
        self.key = None
        self.asr = None

    def light_mer(self, assets, device, stages):
        from scripts.light_mer_adapter import CHECKPOINT, SOURCE_REVISION, LightMER, timed

        key = (assets.resolve(), device)
        if self.model is not None:
            if key != self.key:
                raise ValueError("A resident worker serves one checkpoint and device")
            return self.model
        with timed(stages, "asset_check"):
            _verify_assets(assets, CHECKPOINT, SOURCE_REVISION)
        with timed(stages, "load"):
            options = {} if self.subtitle_mode == "full" else {"subtitle_mode": self.subtitle_mode}
            self.model = LightMER(assets, device=device, project=STATE_ROOT, **options)
        self.key = key
        return self.model

    def transcribe(self, pcm, sample_rate):
        from emotion_assistant.models import ModelHub

        if self.asr is None:
            self.asr = ModelHub(MODELS)
        return _transcribe(pcm, sample_rate, self.asr)


def _export_evidence(path, frames, pcm, transcript):
    import numpy as np

    payload = {}
    if frames:
        indices = np.linspace(0, len(frames) - 1, min(len(frames), 4), dtype=int)
        payload["frames"] = np.stack([frames[index] for index in indices]).astype(np.uint8, copy=False)
    if pcm is not None and len(pcm):
        offset = max(0, (len(pcm) - 128_000) // 2)
        payload["audio"] = np.asarray(pcm[offset:offset + 128_000], dtype=np.float32)
    if transcript:
        payload["transcript"] = np.asarray(transcript[:320])
    with path.open("wb") as output:
        np.savez(output, **payload)


def infer_media(media, *, assets=DEFAULT_ASSETS, condition="complete", transcript_file=None, device="cuda",
                reliability_profile=None, session=None, evidence_output=None, probe_views=False, head_features=False,
                prepared_cache=None, head_profile=None):
    started = perf_counter()
    base = {"model": MODEL, "version": MODEL, "route": ROUTE, "label": None, "scores": None,
            "evidence": [], "used_modalities": [], "kind": None, "duration_s": None, "reasons": [],
            "requested_condition": condition}
    stages = dict(asset_check=0.0, load=0.0, transcription=0.0)

    def finish(status, **fields):
        return {**base, **fields, "status": status,
                "timing": {"total_s": perf_counter() - started, "stages_s": stages}}

    configure_environment()
    sys.path.extend(str(path) for path in (RUNTIME / "uemo-d1/deps", STATE_ROOT / ".venv/Lib/site-packages")
                    if path.is_dir() and str(path) not in sys.path)
    session = session if session is not None else WorkerSession()
    try:
        if prepared_cache is None:
            metadata = _metadata(media)
        else:
            from scripts.light_mer_adapter import bind_prepared_cache

            bind_prepared_cache(media, prepared_cache, session.subtitle_mode)
            if "metadata" not in prepared_cache:
                prepared_cache["metadata"] = _metadata(media)
            metadata = prepared_cache["metadata"]
    except (ValueError, OSError):
        return finish("error", reasons=["待识别的媒体文件无法读取。"])
    kind, duration, has_audio = metadata
    base.update(kind=kind, duration_s=duration)
    if kind is None:
        return finish("insufficient_evidence", reasons=["文件中没有可用的音频或画面。"])
    if duration is not None and (not math.isfinite(duration) or not 0 < duration <= 60):
        return finish("unsupported_duration", reasons=["Light-MER 适用于 60 秒以内的声画片段。"])
    try:
        from scripts.light_mer_adapter import (
            SAMPLE_RATE, UNEVALUATED_AUDIO, decode_audio, timed,
        )

        inference_options = {}
        if reliability_profile is not None:
            from scripts.light_mer_reliability import FEATURE_COUNTS

            if reliability_profile.get("model_sha256") != STAGE_SHA256:
                raise ValueError("Calibration profile does not match the Light-MER checkpoint")
            mode = reliability_profile.get("mode")
            if mode == "evidence_arbitration":
                inference_options["arbitration_profile"] = reliability_profile
            elif mode == "quality_soft_gate":
                from scripts.light_mer_quality import validated_strengths

                validated_strengths(reliability_profile)
                inference_options["quality_profile"] = reliability_profile
            elif mode not in FEATURE_COUNTS:
                raise ValueError("Unknown Light-MER calibration profile")
        model = session.light_mer(assets, device, stages)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError):
        return finish("unavailable", reasons=["Light-MER 的模型文件或运行环境未准备好。"])

    text = ""
    transcript_source = "withheld" if condition == "no_text" else "none"
    transcript_state = "skipped"
    decoded_audio = UNEVALUATED_AUDIO if has_audio else None
    shared_decode = {}
    try:
        if prepared_cache is not None and has_audio and condition != "no_audio":
            if "audio" not in prepared_cache:
                with timed(shared_decode, "audio_decode"):
                    prepared_cache["audio"] = decode_audio(media)
            decoded_audio = prepared_cache["audio"]
        if condition != "no_text" and transcript_file is not None:
            text = transcript_file.read_text(encoding="utf-8-sig").strip()
            transcript_source, transcript_state = "provided", "ok" if text else "empty"
        elif condition in TRANSCRIBE and has_audio:
            if decoded_audio is UNEVALUATED_AUDIO:
                with timed(shared_decode, "audio_decode"):
                    decoded_audio = decode_audio(media)
            if decoded_audio is not None:
                transcript_source = "local_sensevoice"
                if prepared_cache is not None and "transcription" in prepared_cache:
                    text, transcript_state = prepared_cache["transcription"]
                else:
                    with timed(stages, "transcription"):
                        try:
                            text, transcript_state = session.transcribe(decoded_audio, SAMPLE_RATE)
                        except (ImportError, ValueError, OSError, RuntimeError, KeyError):
                            transcript_state = "unavailable"
                    if prepared_cache is not None and transcript_state in ("ok", "no_speech"):
                        prepared_cache["transcription"] = (text, transcript_state)
            else:
                transcript_state = "no_usable_audio"
        if "quality_profile" in inference_options:
            inference_options["transcript_source"] = transcript_source
        if probe_views:
            inference_options["probe_views"] = True
        compatible_head = (
            isinstance(head_profile, dict) and head_profile.get("model_sha256", STAGE_SHA256) == STAGE_SHA256
            and "quality_profile" not in inference_options
        )
        if head_features or compatible_head:
            inference_options["head_features"] = True
        if prepared_cache is not None:
            inference_options["prepared_cache"] = prepared_cache
        if evidence_output is not None:
            def export(frames, pcm, transcript):
                with timed(stages, "review_evidence"):
                    _export_evidence(evidence_output, frames, pcm, transcript)

            inference_options["evidence_sink"] = export
        prediction = model.predict(media, condition, text, decoded_audio=decoded_audio, **inference_options)
        stages.update(prediction.pop("stages_s"), **shared_decode)
        if (reliability_profile is not None and "quality_profile" not in inference_options
                and "arbitration_profile" not in inference_options):
            from scripts.light_mer_reliability import apply_profile

            with timed(stages, "reliability_calibration"):
                prediction = apply_profile(prediction, reliability_profile)
    except ImportError:
        stages.update(shared_decode)
        return finish("unavailable", reasons=["Light-MER 的声画处理依赖未准备好。"])
    except (OSError, ValueError, RuntimeError):
        stages.update(shared_decode)
        return finish("error", reasons=["Light-MER 未能完成这段原片的分析。"])

    used = prediction["evidence"]
    details = []
    if transcript_state == "unavailable":
        details.append("本段转写未能获取，使用已取得的证据。")
    if not used:
        details.append("本段没有可用于判断的证据。")
    elif prediction.get("fallback_reason") and transcript_state != "unavailable":
        names = {"audio": "声音", "text": "文字", "visual": "画面"}
        omitted = {"no_visual": "visual", "no_audio": "audio", "no_text": "text"}.get(condition)
        missing = set(names) - set(used) - {omitted}
        if missing:
            details.append(f"本段未取得{'、'.join(names[key] for key in sorted(missing))}证据。")
    audit = {key: prediction[key] for key in ("arbitration_performed", "arbitration_alternate_label",
                                             "arbitration_dropped", "arbitration_weight", "arbitration_status",
                                             "reliability_neutral_logit_shift", "quality_weights",
                                             "quality_signals", "progressive_views") if key in prediction}
    if head_features and "head_features" in prediction:
        audit["head_features"] = prediction["head_features"]
    if head_profile is not None:
        head = {"status": "unavailable", "label": None, "scores": None}
        if compatible_head:
            try:
                from emotion_assistant.light_mer_head import predict_head

                with timed(stages, "head_classifier"):
                    classified = predict_head(prediction.get("head_features", {}), head_profile)
                head = {"status": "ok" if classified["label"] is not None else "insufficient_features", **classified}
            except (ImportError, ArithmeticError, KeyError, TypeError, ValueError):
                pass
        audit["head_prediction"] = head
    return finish("ok" if prediction["label"] is not None else "insufficient_evidence",
                  label=prediction["label"], scores=prediction["scores"], evidence=used, used_modalities=used,
                  media_preparation=prediction.get("media_preparation", {}), reasons=details,
                  transcription={"source": transcript_source, "status": transcript_state},
                  transcript=text if "text" in used else None,
                  raw_label_probability=prediction.get("raw_label_probability"), **audit)


def _serve(assets, device, subtitle_mode, head_profile=None):
    wire = sys.stdout
    session = WorkerSession(subtitle_mode)
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["id"]
            if request.get("condition", "complete") not in CONDITIONS:
                raise ValueError("Unrecognized input condition")
            with redirect_stdout(sys.stderr):
                result = infer_media(
                    Path(request["media"]), assets=assets, device=device, session=session,
                    condition=request.get("condition", "complete"),
                    transcript_file=Path(request["transcript"]) if request.get("transcript") else None,
                    evidence_output=Path(request["evidence_output"]) if request.get("evidence_output") else None,
                    probe_views=request.get("probe_views") is True,
                    head_features=request.get("head_features") is True,
                    head_profile=head_profile,
                )
            response = {"id": request_id, "result": result}
        except (TypeError, ValueError, OSError, KeyError, RuntimeError) as exc:
            print(f"Light-MER request failed: {type(exc).__name__}", file=sys.stderr)
            response = {"id": request_id, "error": "resident_request_failed"}
        wire.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
        wire.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--condition", choices=CONDITIONS, default="complete")
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--serve", action="store_true", help="Serve multiple clips in one isolated Python process")
    parser.add_argument("--subtitle-mode", choices=("full", "temporal", "parallel"), default="full")
    parser.add_argument("--reliability-profile", type=Path, help="Opt-in Light-MER evidence quality or calibration profile")
    parser.add_argument("--head-features", action="store_true", help="Export the frozen numeric evidence vectors")
    parser.add_argument("--head-profile", type=Path, help="Emit a separate frozen-head prediction from a local profile")
    args = parser.parse_args()
    head_profile = (json.loads(args.head_profile.read_text(encoding="utf-8-sig"))
                    if args.head_profile else None)
    if args.serve:
        _serve(args.assets.resolve(), args.device, args.subtitle_mode, head_profile=head_profile)
        return
    if args.media is None or args.output is None:
        parser.error("--media and --output are required for a single clip")
    profile = (json.loads(args.reliability_profile.read_text(encoding="utf-8-sig"))
               if args.reliability_profile else None)
    result = infer_media(args.media.resolve(), assets=args.assets.resolve(), condition=args.condition,
                         transcript_file=args.transcript, device=args.device, reliability_profile=profile,
                         session=WorkerSession(args.subtitle_mode), head_features=args.head_features,
                         head_profile=head_profile)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(args.output, (json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
