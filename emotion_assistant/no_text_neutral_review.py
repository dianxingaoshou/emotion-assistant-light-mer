"""Selective neutral rescue using independent audio and visual Light-MER views."""

from collections.abc import Mapping
from math import exp, fsum, isfinite, nextafter

from emotion_assistant.light_mer_legacy_fusion import LABELS


VERSION = "no-text-neutral-evidence-v1"
FEATURES = ("joint_neutral_margin", "audio_neutral_margin", "visual_neutral_margin", "guarded_neutral_margin")
MODALITIES = {"av": {"audio", "visual"}, "audio": {"audio"}, "visual": {"visual"}}


def _distribution(prediction, observed):
    if (not isinstance(prediction, Mapping) or prediction.get("status") != "ok" or prediction.get("label") not in LABELS
            or set(prediction.get("used_modalities", ())) != observed):
        return None
    scores = prediction.get("scores")
    if (not isinstance(scores, Mapping) or set(scores) != set(LABELS)
            or any(type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1
                   for value in scores.values())):
        return None
    total = fsum(scores.values())
    if total <= 0 or scores[prediction["label"]] < max(scores.values()) - 1e-8:
        return None
    return {label: value / total for label, value in scores.items()}


def rescue_features(baseline, evidence):
    """Use only observed audio, visual and joint scores for a real neutral disagreement."""
    incumbent = baseline.get("label")
    if incumbent not in {"negative", "positive"} or not isinstance(evidence, Mapping):
        return None, "not_a_polar_anchor"
    anchor = _distribution(baseline, MODALITIES["av"])
    if anchor is None:
        return None, "unusable_polar_anchor"
    if (evidence.get("av") or {}).get("label") != "neutral":
        return None, "no_joint_neutral_vote"
    views = {view: _distribution(evidence.get(view), mask) for view, mask in MODALITIES.items()}
    if any(scores is None for scores in views.values()):
        return None, "unavailable_audio_or_visual_probe"
    if not any(evidence[name]["label"] == "neutral" for name in ("audio", "visual")):
        return None, "no_isolated_neutral_vote"
    return [views[view]["neutral"] - views[view][incumbent] for view in MODALITIES] + [
        anchor["neutral"] - anchor[incumbent],
    ], None


def _sigmoid(logit):
    return 1 / (1 + exp(-max(-50.0, min(50.0, logit))))


def validate_policy(policy):
    if policy.get("version") != VERSION or tuple(policy.get("feature_names", ())) != FEATURES:
        raise ValueError("Unexpected missing-text neutral review policy")
    coeff = policy.get("coefficients", ())
    threshold = policy.get("probability_threshold")
    if (len(coeff) != len(FEATURES) or any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in coeff)
            or type(policy.get("intercept")) not in (int, float) or not isfinite(policy["intercept"])
            or threshold is not None and (type(threshold) not in (float, int) or not 0 < threshold < 1)):
        raise ValueError("Invalid rescue estimator or threshold")


def review_prediction(condition, baseline, evidence, policy):
    label = baseline.get("label")
    scores = baseline.get("scores")
    result = {"label": label, "scores": scores, "reason": "outside_no_text"}
    if condition != "no_text":
        return result
    if label == "neutral":
        return {**result, "reason": "protected_neutral"}
    features, reason = rescue_features(baseline, evidence)
    if features is None:
        return {**result, "reason": reason}
    validate_policy(policy)
    threshold = policy["probability_threshold"]
    probability = _sigmoid(policy["intercept"] + fsum(a * b for a, b in zip(features, policy["coefficients"], strict=True)))
    if threshold is None or probability <= threshold:
        return {**result, "reason": "review_disabled" if threshold is None else "insufficient_rescue_value",
                "rescue_probability": probability}
    adjusted = {**scores, "neutral": nextafter(float(scores[label]), float("inf"))}
    total = fsum(adjusted.values())
    adjusted = {name: value / total for name, value in adjusted.items()}
    if adjusted["neutral"] <= adjusted[label]:
        adjusted["neutral"] = nextafter(adjusted[label], float("inf"))
    return {"label": "neutral", "scores": adjusted, "reason": "corroborated_neutral_rescue",
            "rescue_probability": probability}
