"""Optional neutral-score calibration for the frozen Light-MER classifier."""

import math


LABELS = ("negative", "neutral", "positive")
MODALITIES = ("audio", "text", "visual")
FEATURE_COUNTS = {"global": 1, "availability": 4, "reliability": 7}
MAX_LOGIT_SHIFT = 1.5


def counterfactual_needed(prediction):
    scores = prediction.get("scores")
    if not scores or len(prediction.get("evidence", ())) < 2:
        return False
    first, second, _ = sorted(scores.values(), reverse=True)
    mass = prediction.get("raw_label_probability")
    return first - second <= 0.35 or (mass is not None and math.isfinite(mass) and mass <= 0.25)


def _neutral_log_odds(prediction):
    neutral = min(1 - 1e-8, max(1e-8, prediction["scores"]["neutral"]))
    return math.log(neutral) - math.log1p(-neutral)


def features(prediction, mode, counterfactual=None):
    if mode != "counterfactual" and mode not in FEATURE_COUNTS:
        raise ValueError("Unknown Light-MER calibration feature set")
    evidence = set(prediction.get("evidence", ()))
    meta = prediction.get("media_preparation", {})
    frames = meta.get("decoded_frames", 0)
    visible = meta.get("face_frames", 0)
    face_fraction = min(1.0, visible / frames) if frames and "visual" in evidence else 0.0
    mass = prediction.get("raw_label_probability")
    if mass is None or not math.isfinite(mass):
        mass = 0.0
    positive = prediction["scores"]["positive"]
    negative = prediction["scores"]["negative"]
    directional_margin = abs(positive - negative) / max(1e-9, positive + negative)
    vector = (1.0, *(float(modality not in evidence) for modality in MODALITIES),
              min(1.0, max(0.0, mass)) - 0.5, face_fraction, directional_margin - 0.5)
    if mode != "counterfactual":
        return vector[:FEATURE_COUNTS[mode]]
    if counterfactual_needed(prediction) and counterfactual and counterfactual.get("scores"):
        difference = _neutral_log_odds(counterfactual) - _neutral_log_odds(prediction)
        return (*vector, max(-1.0, min(1.0, difference / 4)))
    return (*vector, 0.0)


def apply_profile(prediction, profile, counterfactual=None):
    """Shift only the neutral logit and preserve the directional ordering."""
    if prediction.get("label") not in LABELS:
        return prediction
    vector = features(prediction, profile["mode"], counterfactual)
    weights = profile["weights"]
    if len(vector) != len(weights) or not all(math.isfinite(weight) for weight in weights):
        raise ValueError("Invalid Light-MER calibration coefficients")
    shift = max(-MAX_LOGIT_SHIFT, min(MAX_LOGIT_SHIFT, math.fsum(a * b for a, b in zip(vector, weights))))
    scores = dict(prediction["scores"])
    if set(scores) != set(LABELS):
        raise ValueError("Invalid Light-MER score labels")
    scores["neutral"] *= math.exp(shift)
    total = math.fsum(scores.values())
    scores = {label: scores[label] / total for label in LABELS}
    return {**prediction, "label": max(scores, key=scores.__getitem__), "scores": scores,
            "reliability_neutral_logit_shift": shift}
