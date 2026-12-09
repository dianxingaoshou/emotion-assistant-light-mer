"""Use a frozen Light-MER head to revisit an audio-masked guarded prediction."""

from collections.abc import Mapping
from math import fsum, isfinite

from emotion_assistant.light_mer_legacy_fusion import LABELS


VERSION = "light-mer-no-audio-assist-v1"
DIRECTIONS = ("neutral_only", "all")


def validate_policy(policy):
    if policy.get("version") != VERSION or policy.get("direction") not in DIRECTIONS:
        raise ValueError("Invalid no-audio review policy")
    margin = policy["min_net_margin"]
    if margin is not None and (type(margin) not in (int, float) or not isfinite(margin) or not 0 <= margin <= 1):
        raise ValueError("Invalid no-audio review margin")


def _scores(prediction):
    modalities = prediction.get("used_modalities")
    if (prediction.get("status") != "ok" or not isinstance(modalities, (list, tuple))
            or not set(modalities) <= {"text", "visual"} or "text" not in modalities):
        return None
    scores = prediction.get("scores")
    if not isinstance(scores, Mapping) or set(scores) != set(LABELS):
        return None
    if any(type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1 for value in scores.values()):
        return None
    total = fsum(scores.values())
    if total <= 0 or scores.get(prediction.get("label"), -1) < max(scores.values()) - 1e-8:
        return None
    return {label: value / total for label, value in scores.items()}


def review_prediction(condition, baseline, auxiliary, policy):
    """A polar prediction can change only when the competing signed margin is stronger."""
    incumbent = baseline.get("label")
    proposed = auxiliary.get("label")
    if condition != "no_audio":
        return {"label": incumbent, "reason": "outside_no_audio", "evidence_margin": None}
    if incumbent == "neutral":
        return {"label": incumbent, "reason": "protected_neutral", "evidence_margin": None}
    if incumbent not in LABELS or proposed not in LABELS:
        return {"label": incumbent, "reason": "evidence_unavailable", "evidence_margin": None}
    if incumbent == proposed:
        return {"label": incumbent, "reason": "agreement", "evidence_margin": None}

    validate_policy(policy)
    old_scores = _scores(baseline)
    new_scores = _scores(auxiliary)
    if old_scores is None or new_scores is None:
        return {"label": incumbent, "reason": "evidence_unavailable", "evidence_margin": None}
    margin = (new_scores[proposed] - new_scores[incumbent]) - (old_scores[incumbent] - old_scores[proposed])
    if policy["min_net_margin"] is None:
        reason = "policy_disabled"
    elif policy["direction"] == "neutral_only" and proposed != "neutral":
        reason = "direction_excluded"
    elif margin <= policy["min_net_margin"]:
        reason = "below_margin"
    else:
        return {"label": proposed, "reason": "revised", "evidence_margin": margin}
    return {"label": incumbent, "reason": reason, "evidence_margin": margin}
