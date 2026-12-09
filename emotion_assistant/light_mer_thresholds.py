"""Two-stage threshold primitives for optional Light-MER and Qwen review."""

from collections.abc import Mapping
import math


LABELS = ("negative", "neutral", "positive")
CHOICES = (*LABELS, "abstain")
MODALITIES = ("audio", "visual", "text")
REFUSALS = {"abstain", "insufficient_evidence"}


def _probability(value):
    if type(value) in (int, float) and math.isfinite(value) and 0.0 <= value <= 1.0:
        return float(value)
    return None


def _distribution(values, labels):
    if not isinstance(values, Mapping) or set(values) != set(labels):
        return None
    probabilities = {label: _probability(values[label]) for label in labels}
    if None in probabilities.values() or not math.isclose(math.fsum(probabilities.values()), 1.0, abs_tol=1e-5):
        return None
    return probabilities


def _evidence(values):
    if not isinstance(values, (list, tuple, set, frozenset)):
        return ()
    if any(not isinstance(value, str) or value not in MODALITIES for value in values):
        return ()
    return tuple(modality for modality in MODALITIES if modality in values)


def _face_coverage(preparation):
    decoded = preparation.get("decoded_frames")
    usable = preparation.get("face_frames")
    if (type(decoded) not in (int, float) or type(usable) not in (int, float)
            or not math.isfinite(decoded) or not math.isfinite(usable)
            or not 0 <= usable <= decoded or decoded == 0):
        return None
    return usable / decoded


def trigger_features(baseline):
    """Use only quantities available before asking the reviewer."""
    status = baseline.get("status")
    label = baseline.get("label")
    # Saved Light-MER predictions may omit an explicit status.
    refused = label is None and (status is None or status in REFUSALS)
    distribution = _distribution(baseline.get("scores"), LABELS)
    if distribution is None or label not in LABELS or status not in (None, "ok"):
        margin = uncertainty = None
    else:
        highest, runner_up, _ = sorted(distribution.values(), reverse=True)
        margin, uncertainty = highest - runner_up, 1.0 - highest
    preparation = baseline.get("media_preparation")
    return {
        "refused": refused,
        "uncertainty": uncertainty,
        "top_two_gap": margin,
        "raw_label_mass": _probability(baseline.get("raw_label_probability")),
        "face_coverage": _face_coverage(preparation) if isinstance(preparation, Mapping) else None,
        "evidence": _evidence(baseline.get("evidence", baseline.get("used_modalities"))),
    }


def override_features(baseline, review):
    """Measure reviewer strength and change from the initial distribution.

    Reviewer confidence and margin account for all four choices, including
    abstention. Total-variation disagreement uses the three common classes
    after conditioning reviewer probabilities on answering.
    """
    reviewer = _distribution(review.get("scores"), CHOICES)
    primary = _distribution(baseline.get("scores"), LABELS)
    label = review.get("label")
    confidence = margin = disagreement = None
    if review.get("status") == "ok" and reviewer is not None and label in LABELS:
        confidence = reviewer[label]
        margin = max(0.0, confidence - max(value for key, value in reviewer.items() if key != label))
        common_mass = math.fsum(reviewer[key] for key in LABELS)
        if common_mass > 0 and primary is not None:
            disagreement = 0.5 * math.fsum(abs(primary[key] - reviewer[key] / common_mass) for key in LABELS)
            disagreement = min(1.0, disagreement)
    return {
        "labels_differ": label in LABELS and label != baseline.get("label"),
        "review_confidence": confidence,
        "review_margin": margin,
        "review_label_mass": _probability(review.get("options_mass")),
        "disagreement": disagreement,
    }


def _cutoff(section, name):
    raw = section.get(name)
    value = _probability(raw)
    if raw is not None and value is None:
        raise ValueError(f"Invalid Light-MER reviewer cutoff: {name}")
    return value


def _wins_choice(scores, label):
    return scores is not None and label in LABELS and scores[label] > max(
        value for name, value in scores.items() if name != label
    )


def should_review(baseline, policy):
    """Any configured trigger can request review over existing evidence."""
    observed = trigger_features(baseline)
    if not observed["evidence"]:
        return False
    settings = policy.get("trigger") or {}
    if observed["refused"]:
        return settings.get("review_refusal") is True
    if baseline.get("label") not in LABELS or baseline.get("status") not in (None, "ok"):
        return False

    constraints = (
        ("min_uncertainty", "uncertainty", True),
        ("max_margin", "top_two_gap", False),
        ("max_label_mass", "raw_label_mass", False),
        ("max_face_coverage", "face_coverage", False),
    )
    for setting, feature, lower_bound in constraints:
        cutoff = _cutoff(settings, setting)
        value = observed[feature]
        if cutoff is not None and value is not None and (value >= cutoff if lower_bound else value <= cutoff):
            return True
    return False


def review_override_allowed(baseline, review, policy):
    """Allow a changed answer only after independent post-review checks."""
    if review.get("status") != "ok":
        return False
    settings = policy.get("override") or {}
    initial = trigger_features(baseline)
    if initial["refused"]:
        if settings.get("allow_refusal") is not True:
            return False
    elif baseline.get("status") not in (None, "ok") or baseline.get("label") not in LABELS:
        return False
    available = set(initial["evidence"])
    seen = set(_evidence(review.get("seen")))
    if not seen or not seen <= available or (settings.get("require_same_evidence") is True and seen != available):
        return False
    reviewer = _distribution(review.get("scores"), CHOICES)
    label = review.get("label")
    if not _wins_choice(reviewer, label):
        return False
    observed = override_features(baseline, review)
    if not observed["labels_differ"]:
        return False

    minimums = {
        "min_confidence": "review_confidence",
        "min_margin": "review_margin",
        "min_label_mass": "review_label_mass",
        "min_disagreement": "disagreement",
    }
    for setting, feature in minimums.items():
        cutoff = _cutoff(settings, setting)
        value = observed[feature]
        if cutoff is not None and (value is None or value < cutoff):
            return False
    return True


def debias_review(review, priors, strength, max_log_shift=2.5):
    """Adjust the three conditional class scores while keeping abstention intact."""
    adjusted = dict(review)
    if review.get("status") != "ok":
        return adjusted
    raw = _distribution(review.get("scores"), CHOICES)
    if not _wins_choice(raw, review.get("label")):
        return adjusted
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
           for value in (strength, max_log_shift)):
        raise ValueError("Expected finite, nonnegative review calibration parameters")
    if not isinstance(priors, Mapping) or set(priors) != set(LABELS) or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in priors.values()):
        raise ValueError("Review class priors must contain a positive mass for every class")
    if strength == 0 or max_log_shift == 0:
        return adjusted

    log_priors = {label: math.log(priors[label]) for label in LABELS}
    center = math.fsum(log_priors.values()) / len(LABELS)
    log_adjusted = {}
    for label in LABELS:
        change = -strength * (log_priors[label] - center)
        clipped = max(-max_log_shift, min(max_log_shift, change))
        log_adjusted[label] = math.log(raw[label]) + clipped if raw[label] > 0 else -math.inf
    offset = max(log_adjusted.values())
    weights = {label: math.exp(value - offset) for label, value in log_adjusted.items()}
    scale = (1.0 - raw["abstain"]) / math.fsum(weights.values())
    scores = {**{label: weight * scale for label, weight in weights.items()}, "abstain": raw["abstain"]}
    label = max(LABELS, key=scores.__getitem__)
    if scores[label] > scores["abstain"]:
        return {**adjusted, "scores": scores, "label": label}
    return {**adjusted, "scores": scores, "label": None, "status": "abstain"}


def _pair_cutoff(settings, name):
    value = settings.get(name)
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1):
        raise ValueError(f"Invalid Light-MER reviewer pair cutoff: {name}")
    return value


def accept_debiased_override(baseline, raw_review, calibrated, policy):
    """Veto changes the source reviewer or shared-evidence checks cannot support."""
    raw = _distribution(raw_review.get("scores"), CHOICES)
    if raw_review.get("status") != "ok" or not _wins_choice(raw, raw_review.get("label")):
        return False
    if _evidence(raw_review.get("seen")) != _evidence(calibrated.get("seen")):
        return False
    if not review_override_allowed(baseline, {**calibrated, "options_mass": raw_review.get("options_mass")}, policy):
        return False
    adjusted = calibrated["scores"]
    if not math.isclose(adjusted["abstain"], raw["abstain"], rel_tol=0.0, abs_tol=1e-12):
        return False

    settings = policy.get("override") or {}
    original, new = baseline.get("label"), calibrated["label"]
    raw_cutoff = _cutoff(settings, "min_raw_candidate_score")
    if raw_cutoff is not None and raw[new] < raw_cutoff:
        return False
    pair_cutoff = _cutoff(settings, "min_pair_gain")
    if pair_cutoff is not None and (original not in LABELS or adjusted[new] - adjusted[original] < pair_cutoff):
        return False
    if original not in LABELS:
        return True
    setting = ("min_raw_pair_gain_for_neutral_change" if "neutral" in (original, new)
               else "min_raw_pair_gain_for_polar_flip")
    raw_pair_cutoff = _pair_cutoff(settings, setting)
    return raw_pair_cutoff is None or raw[new] - raw[original] >= raw_pair_cutoff
