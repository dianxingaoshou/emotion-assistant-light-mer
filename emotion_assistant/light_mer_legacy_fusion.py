"""Development-fitted score fusion for Light-MER and a legacy verifier."""

import math
from collections import defaultdict
from collections.abc import Mapping
from statistics import variance


VERSION = "light-mer-legacy-fusion-v1"
LABELS = ("negative", "neutral", "positive")
CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
_MISSING = dict(zip(CONDITIONS[1:], ("visual", "audio", "text"), strict=True))
_MODALITY_NAMES = {"video": "visual", "frames": "visual", "speech": "audio", "transcript": "text"}
_WEIGHTS = (0.0, 0.125, 0.25, 0.375, 0.5)
_BASE_INPUTS = {"original": "light", "head": "head"}
_SUCCESS = {None, "ok", "success"}
_DEVELOPMENT = {None, "dev", "development", "valid", "validation"}


def _modalities(result):
    values = result.get("used_modalities") or result.get("seen") or result.get("evidence") or ()
    if not isinstance(values, (list, tuple, set, frozenset)):
        return []
    names = [_MODALITY_NAMES.get(value, value) for value in values if isinstance(value, str)]
    return sorted(set(names) & {"audio", "text", "visual"})


def _distribution(result):
    if not isinstance(result, Mapping) or result.get("label") not in LABELS:
        return None
    if result.get("status") not in _SUCCESS:
        return None
    values = result.get("scores")
    if not isinstance(values, Mapping):
        return None
    scores = tuple(values.get(label) for label in LABELS)
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in scores):
        return None
    total = math.fsum(scores)
    return tuple(value / total for value in scores) if total else None


def _legacy_distribution(result, condition):
    scores = _distribution(result)
    if scores is None or _MISSING.get(condition) in _modalities(result):
        return None
    return scores


def _mix(first, second, weight):
    return tuple((1 - weight) * a + weight * b for a, b in zip(first, second, strict=True))


def combine(light, legacy, condition, profile):
    """Blend a valid pair and retain the light result on unusable legacy evidence."""
    result = dict(light or {})
    result.setdefault("label", None)
    result.setdefault("scores", None)
    result.update(legacy_weight=0.0, legacy_changed_label=False, fusion_status="light_only")
    if profile is None or condition not in CONDITIONS:
        return result
    if profile.get("version", VERSION) != VERSION:
        raise ValueError("Invalid Light-MER legacy fusion profile version")
    weight = profile.get("condition_weights", {}).get(condition, profile.get("pooled_weight", 0.0))
    if not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 0.5:
        raise ValueError("Legacy fusion weight must be between zero and one half")
    if not weight:
        return result

    first = _distribution(light)
    second = _legacy_distribution(legacy, condition)
    if first is None or second is None:
        result["fusion_status"] = "legacy_unavailable" if second is None else "light_unavailable"
        return result

    blended = dict(zip(LABELS, _mix(first, second, weight), strict=True))
    original = result["label"]
    label = max(LABELS, key=lambda name: (blended[name], name == original))
    result.update(
        label=label,
        scores=blended,
        used_modalities=sorted(set(_modalities(light)) | set(_modalities(legacy))),
        legacy_weight=weight,
        legacy_changed_label=label != original,
        fusion_status="blended",
    )
    return result


def protect_neutral(blended, original, head, strength):
    """Raise neutral support only when an existing light classifier predicts neutral."""
    if not isinstance(strength, (int, float)) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Neutral protection strength must be between zero and one")
    result = dict(blended)
    current = _distribution(blended)
    supporting = [_distribution(source) for source in (original, head) if source.get("label") == "neutral"]
    target = max((scores[1] for scores in supporting if scores is not None), default=0.)
    if not strength or current is None or target <= current[1]:
        return result
    neutral = current[1] + strength * (target - current[1])
    polar_mass = current[0] + current[2]
    scale = (1 - neutral) / polar_mass
    probabilities = dict(zip(LABELS, (current[0] * scale, neutral, current[2] * scale), strict=True))
    result.update(scores=probabilities, label=max(LABELS, key=probabilities.__getitem__))
    return result


def guard_neutral_revision(blended, original, head, condition, profile):
    """Let the strength of existing neutral support govern changes to fusion."""
    settings = profile.get("by_condition", {}).get(condition, profile["shared"])
    if blended.get("label") == "neutral":
        return dict(blended)
    current = _distribution(blended)
    votes = sum(source.get("label") == "neutral" and _distribution(source) is not None
                for source in (original, head))
    if current is None or not votes:
        return dict(blended)
    if votes == 1 and max(current[0], current[2]) - current[1] > settings["single_max_gap"]:
        return dict(blended)
    strength = settings["agreement_strength"] if votes == 2 else settings["single_strength"]
    return protect_neutral(blended, original, head, strength)


def _pairs(rows, input_key):
    result = []
    for row in rows:
        first = _distribution(row.get(input_key))
        second = _legacy_distribution(row.get("legacy"), row["condition"])
        if first is not None and second is not None:
            result.append((row, first, second))
    return result


def _brier(scores, label_index):
    return math.fsum((score - (index == label_index)) ** 2 for index, score in enumerate(scores))


def _source_gains(pairs, anchor, weight):
    """Estimate the gain and its standard error with equal dataset/source weights."""
    groups = defaultdict(lambda: defaultdict(list))
    for row, first, second in pairs:
        index = LABELS.index(row["truth"])
        before = _brier(_mix(first, second, anchor), index)
        after = _brier(_mix(first, second, weight), index)
        groups[row["dataset"]][row["source"]].append(before - after)

    gains = [[math.fsum(values) / len(values) for values in sources.values()] for sources in groups.values()]
    average = math.fsum(math.fsum(values) / len(values) for values in gains) / len(gains)
    error = math.sqrt(math.fsum(variance(values) / len(values) for values in gains)) / len(gains)
    return average, error


def _choose(pairs, anchor, *, minimum_rows, required_datasets):
    inputs = defaultdict(set)
    for row, _, _ in pairs:
        inputs[row["dataset"]].add(row["source"])
    n_sources = sum(len(sources) for sources in inputs.values())
    stats = {"paired_rows": len(pairs), "sources_by_dataset": {key: len(inputs[key]) for key in sorted(inputs)}}
    if (len(pairs) < minimum_rows or n_sources < 6 or set(inputs) != required_datasets
            or any(len(sources) < 3 for sources in inputs.values())
            or {row["truth"] for row, _, _ in pairs} != set(LABELS)):
        return anchor, {**stats, "decision": "insufficient_development_support"}

    candidates = [(weight, *_source_gains(pairs, anchor, weight)) for weight in sorted({*_WEIGHTS, anchor})]
    weight, gain, error = max(candidates, key=lambda item: (round(item[1] - item[2], 12), -abs(item[0] - anchor), -item[0]))
    return weight, {**stats, "decision": "tuned" if weight != anchor else "kept_anchor",
                    "brier_gain": gain, "source_standard_error": error}


def _profile(input_key, name, pooled, weights=None, diagnostics=None):
    return {"version": VERSION, "input": input_key, "name": name, "pooled_weight": pooled,
            "condition_weights": weights or {}, "calibration": "none", "diagnostics": diagnostics or {}}


def fit_profiles(dev_rows):
    """Fit pooled and condition-specific controls using source-grouped development only.

    Brier score supplies a continuous selection objective for small cohorts. A candidate
    must beat its anchor after one source standard error. Per-condition estimates are
    shrunk toward the pooled anchor by source count. Raw model score scales are retained.
    """
    rows = list(dev_rows)
    for row in rows:
        if row.get("split") not in _DEVELOPMENT:
            raise ValueError("Legacy fusion profiles require development rows")
        if not row.get("dataset") or not row.get("source"):
            raise ValueError("Development rows require a dataset and a source")
        if row.get("condition") not in CONDITIONS or row.get("truth") not in LABELS:
            raise ValueError("Unknown development condition or emotion label")

    datasets = {row["dataset"] for row in rows}
    profiles = {}
    for name, input_key in _BASE_INPUTS.items():
        pairs = _pairs(rows, input_key)
        pooled, pooled_stats = _choose(pairs, 0.0, minimum_rows=24, required_datasets=datasets)
        weights, mask_stats = {}, {}
        for condition in CONDITIONS:
            selected, stats = _choose([pair for pair in pairs if pair[0]["condition"] == condition],
                                      pooled, minimum_rows=12, required_datasets=datasets)
            n_sources = sum(stats["sources_by_dataset"].values())
            shrinkage = n_sources / (n_sources + 8)
            weights[condition] = pooled + shrinkage * (selected - pooled)
            mask_stats[condition] = {**stats, "grid_weight": selected, "deployed_weight": weights[condition]}
        profiles[f"{name}_fixed"] = _profile(input_key, "fixed", 0.5)
        profiles[f"{name}_pooled"] = _profile(input_key, "pooled", pooled, diagnostics=pooled_stats)
        profiles[f"{name}_masked"] = _profile(input_key, "masked", pooled, weights,
                                                 {"pooled": pooled_stats, "conditions": mask_stats})
    return profiles
