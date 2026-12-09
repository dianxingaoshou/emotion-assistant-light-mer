"""Frozen head inference and expected-correction routing for local Qwen."""

from . import light_mer_review_policy as ridge
from .light_mer_head import predict_head
from .light_mer_thresholds import LABELS, review_override_allowed


def apply_head(initial, profile):
    features = initial.get("head_features")
    if initial.get("status") != "ok" or not features:
        return initial
    return {**initial, **predict_head(features, profile)}


def gate_features(primary, condition):
    return ridge.features(primary, condition)


def gate_score(primary, condition, profile):
    if profile.get("disabled") or primary.get("status") != "ok" or not primary.get("used_modalities"):
        return None
    return ridge.predict(profile["gain_model"], gate_features(primary, condition))


def should_request(score, condition, profile):
    threshold = profile["thresholds"].get(condition)
    return score is not None and threshold is not None and score > 0.0 and score >= threshold


def use_reviewer(primary, reply, profile):
    if not review_override_allowed(primary, reply, profile):
        return primary
    probabilities = reply["scores"]
    answering_mass = sum(probabilities[label] for label in LABELS)
    return {**primary, "label": reply["label"],
            "scores": {label: probabilities[label] / answering_mass for label in LABELS}}
