import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import sys
from time import monotonic

import pytest

from emotion_assistant import clip_recognition, desktop_teacher
from emotion_assistant.light_mer_resident import LightMERResident
from emotion_assistant.local_media import MediaCancelled


def prediction():
    return {
        "model": desktop_teacher.LIGHT_MER_MODEL,
        "status": "ok",
        "label": "positive",
        "scores": {"negative": 0.1, "neutral": 0.2, "positive": 0.7},
        "used_modalities": ["audio", "visual"],
        "duration_s": 2.0,
    }


def test_light_mer_import_skips_the_old_analysis(monkeypatch, tmp_path):
    source = tmp_path / "recording.mp4"
    calls = []

    def recognize(path, **options):
        calls.append((path, options["transcribe"]))
        return prediction()

    monkeypatch.setattr(desktop_teacher, "analyze_light_mer_media", recognize)
    monkeypatch.setattr(clip_recognition, "analyze_media", lambda *a, **k: pytest.fail("Unexpected timeline analysis"))
    result = clip_recognition.analyze_foundation_media(
        source, model_dir=tmp_path, on_sample=None, cancelled=lambda: False, transcribe=False, light_mer=True,
    )
    assert calls == [(source, False)]
    assert result["kind"] == "video"
    assert result["duration_s"] == 2.0
    assert result["foundation_clip"]["route"] == "light_mer_only"
    assert "Light-MER" in clip_recognition.format_clip_result(result["foundation_clip"])


def test_cancelled_import_does_not_publish_a_result(monkeypatch, tmp_path):
    monkeypatch.setattr(desktop_teacher, "analyze_light_mer_media", lambda *a, **k: prediction())
    with pytest.raises(MediaCancelled):
        clip_recognition.analyze_foundation_media(
            tmp_path / "file.wav", model_dir=tmp_path, on_sample=None, cancelled=lambda: True, light_mer=True,
        )


def test_live_light_mer_cleans_private_clip(monkeypatch, tmp_path):
    written = []
    clip = SimpleNamespace(revoked=Event())
    monkeypatch.setattr(desktop_teacher, "RUNTIME", tmp_path)

    def write(path, incoming):
        assert incoming is clip
        path.write_bytes(b"buffered media")
        written.append(path)

    def recognize(path, *, cancelled, background, combined):
        assert background and combined and not cancelled()
        assert path.read_bytes() == b"buffered media"
        return prediction()

    monkeypatch.setattr(desktop_teacher, "write_live_media", write)
    monkeypatch.setattr(desktop_teacher, "analyze_light_mer_media", recognize)
    result = desktop_teacher.analyze_teacher_live(clip)
    assert result["model"] == desktop_teacher.LIGHT_MER_MODEL
    assert result["route"] == desktop_teacher.LIGHT_MER_GUARDED_ROUTE
    assert len(written) == 1 and not written[0].exists()


def test_live_light_mer_does_not_run_after_consent_revocation(monkeypatch):
    clip = SimpleNamespace(revoked=Event())
    clip.revoked.set()
    monkeypatch.setattr(desktop_teacher, "write_live_media", lambda *a: pytest.fail("Capture was revoked"))
    result = desktop_teacher.analyze_teacher_live(clip)
    assert result["status"] == "error"


def test_resident_worker_reuses_process_for_two_requests(tmp_path):
    command = [sys.executable, "-u", "-c", (
        'import json, os, sys\nfor line in sys.stdin:\n'
        ' row = json.loads(line)\n'
        ' print(json.dumps({"id": row["id"], "result": {"pid": os.getpid()}}))\n'
    )]
    worker = LightMERResident(command, cwd=tmp_path)
    try:
        first = worker.infer({}, deadline=monotonic() + 4, cancelled=lambda: False)
        second = worker.infer({}, deadline=monotonic() + 4, cancelled=lambda: False)
        assert first and first == second
        assert worker.infer({}, deadline=monotonic() - 1, cancelled=lambda: False) is None
    finally:
        worker.close()


def test_timed_out_qwen_review_retains_original_prediction():
    initial = prediction()
    output = desktop_teacher._refine_prediction(initial, {"status": "timeout", "label": None, "seconds": 1.2})
    assert output["label"] == initial["label"]
    assert output["scores"] == initial["scores"]
    assert output["review"] == {"status": "timeout", "accepted": False, "initial_label": "positive", "seconds": 1.2}


def test_valid_qwen_review_normalizes_only_the_three_display_labels():
    initial = prediction()
    review = {"status": "ok", "label": "negative", "seen": ["visual", "audio"],
              "scores": {"negative": .5, "neutral": .2, "positive": .1, "abstain": .2}}
    output = desktop_teacher._refine_prediction(initial, review)
    assert output["label"] == "negative" and output["review"]["accepted"]
    assert sum(output["scores"].values()) == pytest.approx(1.0)
    assert "abstain" not in output["scores"]
    assert initial["label"] == "positive"


@pytest.fixture
def installed_light_mer(monkeypatch, tmp_path):
    worker, python = tmp_path / "worker.py", tmp_path / "python"
    worker.touch()
    python.touch()
    (tmp_path / "manifest.json").touch()
    requests = []

    def infer(request, **_):
        requests.append(request)
        if request.get("operation") == "legacy":
            return {**prediction(), "model": desktop_teacher.LEGACY_MODEL}
        if request.get("evidence_output"):
            Path(request["evidence_output"]).touch()
        result = prediction()
        if request.get("guarded_head"):
            result["head_prediction"] = {key: result[key] for key in ("status", "label", "scores")}
        if request.get("probe_views"):
            result["progressive_views"] = [{"tier": "audio", "label": "negative", "evidence": ["audio"]}]
        return result

    monkeypatch.setattr(desktop_teacher, "RUNTIME", tmp_path)
    monkeypatch.setattr(desktop_teacher, "LIGHT_MER_WORKER", worker)
    monkeypatch.setattr(desktop_teacher, "LIGHT_MER_ASSETS", tmp_path)
    monkeypatch.setattr(desktop_teacher, "_runtime", lambda: (tmp_path, python))
    monkeypatch.setattr(desktop_teacher, "_resident_light_mer", lambda _: SimpleNamespace(infer=infer))
    monkeypatch.setattr(desktop_teacher, "_REVIEW_RATE", {})
    monkeypatch.delenv("EMOTION_LIGHT_MER_REVIEW_POLICY", raising=False)
    return requests


def test_live_combination_uses_frozen_head_and_old_teacher(monkeypatch, installed_light_mer):
    def write(path, _):
        path.touch()

    monkeypatch.setattr(desktop_teacher, "write_live_media", write)
    monkeypatch.setattr(desktop_teacher, "_qwen_reviewer", lambda: pytest.fail("Unexpected Qwen startup"))
    result = desktop_teacher.analyze_teacher_live(SimpleNamespace(revoked=Event()))
    assert result["label"] == "positive" and result["route"] == desktop_teacher.LIGHT_MER_GUARDED_ROUTE
    assert result["fusion"]["teacher_used"]
    request, legacy = installed_light_mer
    assert set(request) == {"media", "condition", "guarded_head"} and request["condition"] == "complete"
    assert legacy == {"operation": "legacy", "media": request["media"], "condition": "complete", "transcript": ""}
    assert not Path(request["media"]).exists()


def test_guarded_combination_uses_fixed_half_weight_and_neutral_protection():
    initial = {**prediction(), "label": "neutral", "scores": {"negative": .10, "neutral": .75, "positive": .15}}
    initial = desktop_teacher._normalize(initial, model=desktop_teacher.LIGHT_MER_MODEL)
    head = {"label": "negative", "status": "ok", "used_modalities": ["audio"],
            "scores": {"negative": .55, "neutral": .30, "positive": .15}}
    legacy = {"label": "negative", "status": "ok", "used_modalities": ["visual"],
              "scores": {"negative": .62, "neutral": .23, "positive": .15}}
    result = desktop_teacher._guarded_light_prediction(initial, head, legacy, "no_text")
    assert result["label"] == "neutral"
    assert result["legacy_weight"] == .5
    assert result["scores"]["neutral"] == pytest.approx(.5075)
    assert result["used_modalities"] == ["audio", "visual"]
    assert result["fusion"]["teacher_used"] and result["fusion"]["neutral_protection_applied"]


def test_combined_no_text_shares_no_transcript_and_teacher_timeout_keeps_light_side(
        monkeypatch, installed_light_mer, tmp_path):
    media = tmp_path / "clip.mp4"
    media.touch()
    calls = []

    def infer(request, **_):
        calls.append(request)
        if request.get("operation") == "legacy":
            return None
        original = prediction()
        return {**original, "head_prediction": {key: original[key] for key in ("status", "label", "scores")}}

    monkeypatch.setattr(desktop_teacher, "_resident_light_mer", lambda _: SimpleNamespace(infer=infer))
    result = desktop_teacher.analyze_light_mer_media(media, transcribe=False, combined=True,
                                                     transcript_file=tmp_path / "private.txt")
    assert "transcript" not in calls[0]
    assert calls[1] == {"operation": "legacy", "media": str(media), "condition": "no_text", "transcript": None}
    assert result["label"] == prediction()["label"]
    assert result["fusion_status"] == "legacy_unavailable"
    assert result["fusion"]["teacher_used"] is False


@pytest.mark.parametrize(("trigger", "uses_probe"), [
    ({"min_progressive_disagreement": 1}, True),
    ({"min_progressive_disagreement": 0}, False),
    ({"max_margin": .6}, False),
])
def test_opt_in_threshold_profile_requests_only_necessary_probes(
        monkeypatch, tmp_path, installed_light_mer, trigger, uses_probe):
    path = tmp_path / "clip.mp4"
    path.touch()
    profile = tmp_path / "policy.json"
    profile.write_text(json.dumps({"version": desktop_teacher.THRESHOLD_REVIEW, "budget_seconds": .5,
                                   "budget_fraction": 1, "trigger": trigger,
                                   "override": {"min_confidence": .55}}), encoding="utf-8")
    monkeypatch.setenv("EMOTION_LIGHT_MER_REVIEW_POLICY", str(profile))
    calls = []

    def review(evidence, *, deadline, cancelled):
        assert evidence.is_file() and monotonic() < deadline and not cancelled()
        calls.append(evidence)
        return {"status": "ok", "label": "negative", "seen": ["audio"], "seconds": .1,
                "scores": {"negative": .6, "neutral": .1, "positive": .2, "abstain": .1}}

    monkeypatch.setattr(desktop_teacher, "_qwen_reviewer", lambda: SimpleNamespace(review=review))
    result = desktop_teacher.analyze_light_mer_media(path, transcribe=False)
    assert result["label"] == "negative" and result["review"]["accepted"]
    assert len(calls) == 1 and not calls[0].exists()
    assert installed_light_mer[0]["condition"] == "no_text"
    assert ("probe_views" in installed_light_mer[0]) == uses_probe


def test_threshold_profile_veto_and_refusal_preserve_primary_status():
    review = {"status": "ok", "label": "negative", "seen": ["audio"],
              "scores": {"negative": .6, "neutral": .1, "positive": .2, "abstain": .1}}
    strict = {"version": desktop_teacher.THRESHOLD_REVIEW, "override": {"min_confidence": .7}}
    initial = prediction()
    result = desktop_teacher._refine_prediction(initial, review, strict)
    assert result["label"] == "positive" and not result["review"]["accepted"]
    refusal = {**initial, "status": "insufficient_evidence", "label": None, "scores": None}
    result = desktop_teacher._refine_prediction(refusal, review, strict)
    assert result["status"] == "insufficient_evidence" and result["label"] is None
    rescue = {**strict, "override": {"allow_refusal": True}}
    result = desktop_teacher._refine_prediction(refusal, review, rescue)
    assert result["status"] == "ok" and result["label"] == "negative" and result["review"]["accepted"]


def test_debias_profile_applies_the_active_conditions_prior(monkeypatch, tmp_path, installed_light_mer):
    media = tmp_path / "clip.mp4"
    media.touch()
    config = tmp_path / "debias.json"
    config.write_text(json.dumps({
        "version": desktop_teacher.DEBIAS_REVIEW,
        "budget_seconds": .8,
        "budget_fraction": 1,
        "strength": 1,
        "max_log_shift": 1.5,
        "priors_by_condition": {"no_text": {"negative": .06, "neutral": .85, "positive": .09}},
        "min_uncertainty_by_condition": {"no_text": .2},
        "override": {"require_same_evidence": True},
    }), encoding="utf-8")
    monkeypatch.setenv("EMOTION_LIGHT_MER_REVIEW_POLICY", str(config))
    response = {"status": "ok", "label": "neutral", "seen": ["audio", "visual"],
                "scores": {"negative": .25, "neutral": .58, "positive": .12, "abstain": .05}}
    calls = []

    def review(*args, **kwargs):
        calls.append(args[0])
        return response

    monkeypatch.setattr(desktop_teacher, "_qwen_reviewer", lambda: SimpleNamespace(review=review))
    result = desktop_teacher.analyze_light_mer_media(media, transcribe=False)
    assert result["label"] == "negative" and result["review"]["accepted"]
    assert installed_light_mer[0]["condition"] == "no_text" and "probe_views" not in installed_light_mer[0]
    assert len(calls) == 1
    other = desktop_teacher.analyze_light_mer_media(media, transcribe=True)
    assert other["label"] == "positive" and len(calls) == 1


def test_unavailable_optional_qwen_keeps_original_desktop_path(monkeypatch, tmp_path, installed_light_mer):
    path = tmp_path / "clip.mp4"
    path.touch()
    profile = {"version": desktop_teacher.THRESHOLD_REVIEW, "trigger": {"min_progressive_disagreement": 1}}
    monkeypatch.setattr(desktop_teacher, "_review_policy", lambda: (profile, .5))

    def missing():
        raise RuntimeError("Reviewer cache unavailable")

    monkeypatch.setattr(desktop_teacher, "_qwen_reviewer", missing)
    result = desktop_teacher.analyze_light_mer_media(path)
    assert result["status"] == "ok" and result["label"] == "positive"
    assert set(installed_light_mer[0]) == {"media", "condition"}
