"""Use temporal expressions only when one synchronized face track is available."""

from collections.abc import Mapping

from emotion_assistant import temporal_neutral_guard as temporal


VERSION = "speaker-temporal-neutral-guard-v1"


def evidence_features(unguarded, guarded, evidence, acoustic_neutral_veto=False):
    if not temporal.is_eligible(unguarded, guarded):
        return None, "no_protection_disagreement"
    windows = temporal._windows(evidence)
    if windows is None:
        return None, "no_temporal_evidence"
    identity = evidence.get("speaker_sync")
    if not isinstance(identity, Mapping) or identity.get("status") != "confirmed":
        return None, "unconfirmed_speaker"
    track = identity.get("confirmed_track")
    label = unguarded["label"]
    visual = []
    for window in windows:
        info = window.get("visual_info", {})
        if (type(track) is int and isinstance(info, Mapping) and info.get("status") == "available"
                and info.get("speaker_track") == track):
            visual.append(temporal._margin(window.get("visual"), label, window.get("visual_quality")))
        else:
            if window.get("visual") is not None:
                return None, "unverified_speaker_expression"
            visual.append(None)
    if temporal._persistent(visual) is None:
        return None, "no_adjacent_confirmed_expression"
    if acoustic_neutral_veto:
        supported = 0
        for window in windows:
            scores, quality = window.get("audio"), window.get("audio_quality")
            margin = temporal._margin(scores, label)
            if (margin is not None and temporal._number(quality) and quality >= .15
                    and scores["neutral"] - max(scores["negative"], scores["positive"]) >= .20):
                supported += 1
        if supported >= 2:
            return None, "recurring_acoustic_neutral"
    return temporal.evidence_features(unguarded, guarded, evidence, "temporal")


def review_speaker_prediction(condition, unguarded, guarded, evidence, policy):
    if condition == "no_text":
        veto = policy.get("acoustic_neutral_veto", False)
        if type(veto) is not bool or policy.get("mode") != "temporal":
            raise ValueError("Invalid speaker-confirmed temporal policy")
        features, reason = evidence_features(unguarded, guarded, evidence, veto)
        if features is None:
            return {"label": guarded.get("label"), "scores": guarded.get("scores"), "reason": reason}
    return temporal.review_prediction(condition, unguarded, guarded, evidence, policy)
