"""Selective arbitration over two views of a frozen Light-MER model."""

import math

from scripts.light_mer_reliability import LABELS, counterfactual_needed


MAX_ALTERNATE_WEIGHT = 0.75
FEATURE_COUNT = 6
TOKEN_MODALITY = {"<FaceHere>": "visual", "<AudioHere>": "audio", "<MultiHere>": "joint"}


def counterfactual_drop(found, media_preparation):
    """Follow the frozen study's omission rule over evidence actually present."""
    if len(found) < 2:
        return None
    if "text" in found:
        return "text"
    coverage_low = 2 * media_preparation["face_frames"] < media_preparation["decoded_frames"]
    return "visual" if coverage_low else "audio"


def filtered_tokens(tokens, removed):
    """Remove the joint token whenever either of its two inputs is withheld."""
    if removed in ("visual", "audio"):
        return {key: value for key, value in tokens.items() if TOKEN_MODALITY[key] not in (removed, "joint")}
    return tokens


def _scores(prediction):
    scores = prediction["scores"]
    if set(scores) != set(LABELS) or not all(math.isfinite(score) and 0.0 <= score <= 1.0 for score in scores.values()):
        raise ValueError("Invalid Light-MER arbitration scores")
    if not math.isclose(math.fsum(scores.values()), 1.0, abs_tol=1e-6):
        raise ValueError("Light-MER arbitration scores must sum to one")
    return scores


def _margin(scores):
    first, second, _ = sorted(scores.values(), reverse=True)
    return first - second


def _mass(prediction):
    value = prediction.get("raw_label_probability")
    return min(1.0, max(0.0, value)) if value is not None and math.isfinite(value) else 0.0


def _face_fraction(prediction):
    meta = prediction.get("media_preparation", {})
    frames = meta.get("decoded_frames", 0)
    face_frames = meta.get("face_frames", 0)
    return min(1.0, max(0.0, face_frames / frames)) if frames > 0 and "visual" in prediction.get("evidence", ()) else 0.0


def mixture_features(baseline, alternate):
    """Return bias, changes in margin/mass/neutral score, text omission, and centered face coverage.

    Changes are alternate minus baseline. Margin uses the two highest class
    scores, mass uses the probability of all allowed labels in the vocabulary,
    and face coverage is the detected fraction of the baseline's sampled frames.
    An absent mass or visual modality contributes zero before subtraction.
    """
    primary, alternative = _scores(baseline), _scores(alternate)
    return (1.0, _margin(alternative) - _margin(primary), _mass(alternate) - _mass(baseline),
            alternative["neutral"] - primary["neutral"], float(alternate.get("dropped") == "text"),
            _face_fraction(baseline) - 0.5)


def apply_arbitration(baseline, alternate, profile):
    """Blend an eligible disagreeing view, preserving the base on every other case."""
    label = baseline.get("label")
    if (label not in LABELS or not alternate or alternate.get("label") not in LABELS
            or alternate["label"] == label or not counterfactual_needed(baseline)):
        return baseline

    features = mixture_features(baseline, alternate)
    weights = profile["weights"]
    if len(weights) != FEATURE_COUNT or not all(math.isfinite(weight) for weight in weights):
        raise ValueError("Invalid Light-MER arbitration coefficients")
    logit = math.fsum(feature * weight for feature, weight in zip(features, weights, strict=True))
    odds = math.exp(-abs(logit))
    probability = (1.0 if logit >= 0.0 else odds) / (1.0 + odds)
    weight = MAX_ALTERNATE_WEIGHT * probability
    primary, alternative = baseline["scores"], alternate["scores"]
    scores = {label: (1.0 - weight) * primary[label] + weight * alternative[label] for label in LABELS}
    return {**baseline, "label": max(scores, key=scores.__getitem__), "scores": scores,
            "arbitration_weight": weight, "arbitration_dropped": alternate.get("dropped")}
