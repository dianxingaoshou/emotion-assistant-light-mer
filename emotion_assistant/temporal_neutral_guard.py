"""Use recurring observed polarity to decide when to apply neutral protection."""

from collections.abc import Mapping
from math import exp, fsum, isfinite

from emotion_assistant.light_mer_legacy_fusion import LABELS


VERSION = "temporal-neutral-guard-v1"
MODALITIES = ("audio", "visual")
STATIC_FEATURES = ("unguarded_polar_margin", "protected_polar_margin", "audio_mean", "visual_mean")
TEMPORAL_FEATURES = (*STATIC_FEATURES, "audio_persistence", "visual_persistence", "aligned_persistence")
FEATURES = {"static": STATIC_FEATURES, "temporal": TEMPORAL_FEATURES}


def is_eligible(unguarded, guarded):
    return (unguarded.get("status") == guarded.get("status") == "ok"
            and unguarded.get("label") in {"negative", "positive"} and guarded.get("label") == "neutral"
            and set(unguarded.get("used_modalities", ())) == set(guarded.get("used_modalities", ())) == {"audio", "visual"})


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _margin(scores, label, quality=1.):
    if (not isinstance(scores, Mapping) or set(scores) != set(LABELS) or not _number(quality)
            or not 0 < quality <= 1 or any(not _number(value) or not 0 <= value <= 1 for value in scores.values())):
        return None
    if not .999 <= fsum(scores.values()) <= 1.001:
        return None
    return quality * (scores[label] - scores["neutral"])


def _windows(evidence):
    if not isinstance(evidence, Mapping) or not isinstance(evidence.get("windows"), list):
        return None
    windows = evidence["windows"]
    if len(windows) != 3:
        return None
    previous_end = 0.
    for window in windows:
        if not isinstance(window, Mapping):
            return None
        start, end = window.get("start_s"), window.get("end_s")
        if not _number(start) or not _number(end) or start < previous_end - 1e-6 or end <= start:
            return None
        previous_end = end
    return windows


def _persistent(values):
    adjacent = [min(a, b) for a, b in zip(values, values[1:]) if a is not None and b is not None]
    return max(adjacent) if adjacent else None


def _average(values):
    valid = [value for value in values if value is not None]
    return fsum(valid) / len(valid) if valid else 0.0


def evidence_features(unguarded, guarded, evidence, mode):
    if not is_eligible(unguarded, guarded):
        return None, "no_protection_disagreement"
    windows = _windows(evidence)
    if windows is None:
        return None, "no_temporal_evidence"
    label = unguarded["label"]
    original = _margin(unguarded["scores"], label)
    protected = _margin(guarded["scores"], label)
    if original is None or protected is None:
        return None, "invalid_anchor_scores"
    audio, visual = [
        [_margin(window.get(name), label, window.get(name + "_quality", 0.)) for window in windows]
        for name in MODALITIES
    ]
    sustained = (_persistent(audio), _persistent(visual))
    if all(value is None for value in sustained):
        return None, "no_adjacent_valid_windows"
    average = [original, protected, _average(audio), _average(visual)]
    if mode == "static":
        return average, None
    if not any(value is not None and value > 0 for value in sustained):
        return None, "no_recurring_polar_evidence"
    shared = [min(a, v) if a is not None and v is not None else None for a, v in zip(audio, visual, strict=True)]
    return [*average, *(value or 0.0 for value in sustained), _persistent(shared) or 0.0], None


def validate_policy(policy):
    if policy.get("version") != VERSION or policy.get("mode") not in FEATURES:
        raise ValueError("Unknown temporal neutral protection policy")
    names = FEATURES[policy["mode"]]
    coeff, intercept = policy.get("coefficients", ()), policy.get("intercept")
    threshold = policy.get("probability_threshold")
    if (tuple(policy.get("feature_names", ())) != names or len(coeff) != len(names)
            or any(not _number(value) or value < 0 for value in coeff) or not _number(intercept)
            or threshold is not None and (not _number(threshold) or not 0 < threshold < 1)):
        raise ValueError("Invalid temporal calibration")


def review_prediction(condition, unguarded, guarded, evidence, policy):
    answer = {"label": guarded.get("label"), "scores": guarded.get("scores"), "reason": "outside_no_text"}
    if condition != "no_text":
        return answer
    validate_policy(policy)
    features, reason = evidence_features(unguarded, guarded, evidence, policy["mode"])
    if features is None:
        return {**answer, "reason": reason}
    logit = policy["intercept"] + fsum(x * weight for x, weight in zip(features, policy["coefficients"], strict=True))
    probability = 1 / (1 + exp(-max(-50.0, min(50.0, logit))))
    threshold = policy["probability_threshold"]
    if threshold is not None and probability > threshold:
        return {"label": unguarded["label"], "scores": unguarded["scores"], "reason": "retain_unguarded_polarity",
                "retain_polar_probability": probability}
    return {**answer, "reason": "keep_neutral_protection" if threshold is not None else "calibration_did_not_qualify",
            "retain_polar_probability": probability}
