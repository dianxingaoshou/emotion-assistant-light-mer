"""Keep the frozen temporal model, checking counterevidence before negative overrides."""

from collections.abc import Mapping

from emotion_assistant import temporal_neutral_guard as temporal


VERSION = "temporal-conflict-recheck-v1"
VOICE_VARIANTS = ("off", "two_windows", "adjacent_windows", "all_windows")
EVIDENCE_MIN_QUALITY = .15


def validate_policy(policy):
    face_span = policy["veto"].get("max_face_margin_span")
    if (policy["version"] != VERSION or policy["veto"]["pattern"] not in VOICE_VARIANTS
            or not 0 <= policy["veto"]["margin"] < 1
            or type(policy["veto"]["require_matching_face_window"]) is not bool
            or face_span is not None and not 0 <= face_span < 1
            or policy["recovery_margin"] is not None and not 0 <= policy["recovery_margin"] < 1):
        raise ValueError("Invalid conflict recheck policy")
    temporal.validate_policy(policy["prior_temporal"])
    if policy["prior_temporal"]["mode"] != "temporal":
        raise ValueError("Conflict recheck must extend the previous temporal rule")


def _leading_margin(window, modality, label):
    scores, quality = window.get(modality), window.get(modality + "_quality")
    if temporal._margin(scores, label, quality) is None or quality < EVIDENCE_MIN_QUALITY:
        return None
    return scores[label] - max(value for name, value in scores.items() if name != label)


def _without_face(probe, windows):
    return {**probe, "windows": [{**window, "visual": None, "visual_quality": 0.} for window in windows]}


def _veto_support(unguarded, guarded, probe, windows, policy):
    veto = policy["veto"]
    if veto["pattern"] == "off":
        return False
    valid = []
    observed_face_margins = []
    for window in windows:
        audio = _leading_margin(window, "audio", "neutral")
        face = _leading_margin(window, "visual", "negative")
        same_window_conflict = face is not None and face > 0.
        if face is not None:
            observed_face_margins.append(face)
        valid.append(audio is not None and audio > veto["margin"]
                     and (same_window_conflict or not veto["require_matching_face_window"]))
    if veto["pattern"] == "all_windows":
        recurrent = all(valid)
    elif veto["pattern"] == "adjacent_windows":
        recurrent = any(a and b for a, b in zip(valid, valid[1:]))
    else:
        recurrent = sum(valid) >= 2
    if not recurrent:
        return False
    face_span = veto.get("max_face_margin_span")
    if face_span is not None and (
            len(observed_face_margins) != len(windows)
            or max(observed_face_margins) - min(observed_face_margins) > face_span):
        return False
    removed = temporal.review_prediction("no_text", unguarded, guarded, _without_face(probe, windows),
                                         policy["prior_temporal"])
    return removed["label"] == guarded["label"]


def _confirmed_joint_support(windows, speaker_probe, margin):
    aligned = temporal._windows(speaker_probe)
    if aligned is None:
        return False
    speaker = speaker_probe.get("speaker_sync")
    if not isinstance(speaker, Mapping) or speaker.get("status") != "confirmed":
        return False
    track = speaker.get("confirmed_track")
    if type(track) is not int:
        return False
    same = []
    for audio_window, face_window in zip(windows, aligned, strict=True):
        info = face_window.get("visual_info")
        if (not isinstance(info, Mapping) or info.get("status") != "available"
                or info.get("speaker_track") != track
                or any(audio_window[edge] != face_window[edge] for edge in ("start_s", "end_s"))):
            same.append(False)
            continue
        audio = _leading_margin(audio_window, "audio", "negative")
        face = _leading_margin(face_window, "visual", "negative")
        same.append(audio is not None and face is not None and min(audio, face) > margin)
    return any(a and b for a, b in zip(same, same[1:]))


def review_prediction(condition, unguarded, guarded, old_temporal, probe, policy, *, speaker_probe=None):
    incumbent = {"label": old_temporal.get("label"), "scores": old_temporal.get("scores"),
                 "reason": "keep_frozen_temporal"}
    if (condition != "no_text" or unguarded.get("label") != "negative"
            or not temporal.is_eligible(unguarded, guarded)):
        return incumbent
    windows = temporal._windows(probe)
    if windows is None:
        return incumbent
    if old_temporal["label"] == "negative":
        if _veto_support(unguarded, guarded, probe, windows, policy):
            return {"label": "neutral", "scores": guarded["scores"], "reason": "face_dependent_with_neutral_voice"}
    elif old_temporal["label"] == "neutral":
        margin = policy["recovery_margin"]
        if margin is not None and _confirmed_joint_support(windows, speaker_probe, margin):
            return {"label": "negative", "scores": unguarded["scores"], "reason": "recurrent_confirmed_joint_negative"}
    return incumbent
