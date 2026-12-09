"""Development-only ridge estimate of a review's net recognition benefit."""

import math


LABELS = ("negative", "neutral", "positive")
FEATURE_NAMES = (
    "uncertainty", "top_two_gap", "raw_label_mass", "baseline_neutral", "has_prediction",
    "face_coverage", "audio_activity", "audio_clipped", "has_audio", "has_visual", "has_text",
    "no_visual", "no_audio", "no_text",
)


def _unit(value, default=0.0):
    if not isinstance(value, (float, int)) or not math.isfinite(value):
        return default
    return min(1.0, max(0.0, float(value)))


def features(baseline, condition, quality_signals=None):
    """Return only observations available before an expensive Qwen call."""
    scores = baseline.get("scores") or {}
    ordered = sorted((_unit(scores.get(label)) for label in LABELS), reverse=True)
    evidence = set(baseline.get("evidence") or baseline.get("used_modalities") or [])
    prep = baseline.get("media_preparation") or {}
    quality = quality_signals or baseline.get("quality_signals") or {}
    decoded = prep.get("decoded_frames") or 0
    face_coverage = _unit(prep.get("face_frames", 0) / decoded if decoded else 0.0)
    return dict(zip(FEATURE_NAMES, (
        1.0 - ordered[0], ordered[0] - ordered[1], _unit(baseline.get("raw_label_probability")),
        float(baseline.get("label") == "neutral"), float(baseline.get("label") in LABELS),
        _unit(quality.get("face_frame_fraction"), face_coverage),
        _unit(quality.get("audio_activity_fraction")), _unit(quality.get("audio_clipped_fraction")),
        *(float(modality in evidence) for modality in ("audio", "visual", "text")),
        *(float(condition == value) for value in ("no_visual", "no_audio", "no_text")),
    ), strict=True))


def _solve(matrix, response):
    rows = [list(row) + [target] for row, target in zip(matrix, response, strict=True)]
    columns = len(response)
    for column in range(columns):
        pivot = max(range(column, columns), key=lambda index: abs(rows[index][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        scale = rows[column][column]
        if abs(scale) < 1e-12:
            raise ValueError("Singular ridge system")
        rows[column] = [value / scale for value in rows[column]]
        for index, row in enumerate(rows):
            if index != column:
                weight = row[column]
                rows[index] = [a - weight * b for a, b in zip(row, rows[column], strict=True)]
    return [row[-1] for row in rows]


def fit(examples, penalty=12.0):
    """Fit Qwen minus baseline correctness on paired development outcomes."""
    if not examples or penalty <= 0:
        raise ValueError("Expected paired development cases and positive regularization")
    n = len(examples)
    columns = [[item[name] for item, _ in examples] for name in FEATURE_NAMES]
    means = [math.fsum(values) / n for values in columns]
    scales = [max(1e-8, math.sqrt(math.fsum((value - center) ** 2 for value in values) / n))
              for values, center in zip(columns, means, strict=True)]
    design = [[(item[name] - center) / scale
               for name, center, scale in zip(FEATURE_NAMES, means, scales, strict=True)] for item, _ in examples]
    intercept = math.fsum(target for _, target in examples) / n
    outcomes = [target - intercept for _, target in examples]
    width = len(FEATURE_NAMES)
    matrix = [[math.fsum(row[i] * row[j] for row in design) + (penalty if i == j else 0)
               for j in range(width)] for i in range(width)]
    response = [math.fsum(row[i] * target for row, target in zip(design, outcomes, strict=True)) for i in range(width)]
    return {"version": "light-mer-qwen-net-benefit-v1", "feature_names": list(FEATURE_NAMES),
            "means": means, "scales": scales, "coefficients": _solve(matrix, response), "intercept": intercept,
            "development_examples": n, "penalty": penalty}


def predict(profile, observations):
    if tuple(profile["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Net-benefit policy schema does not match")
    return profile["intercept"] + math.fsum(
        coefficient * (observations[name] - center) / scale
        for name, coefficient, center, scale in zip(
            FEATURE_NAMES, profile["coefficients"], profile["means"], profile["scales"], strict=True
        )
    )


def streaming_thresholds(profile, development, fraction):
    """Freeze validation rank cutoffs with a zero net-benefit floor."""
    thresholds = {}
    conditions = sorted({condition for condition, _ in development})
    for condition in conditions:
        values = sorted((predict(profile, observations) for key, observations in development if key == condition),
                        reverse=True)
        count = min(len(values), max(1, math.floor(fraction * len(values) + .5)))
        thresholds[condition] = max(0.0, values[count - 1])
    return thresholds


def recommend_review(profile, baseline, condition, quality_signals=None):
    """Return the streaming recommendation before a caller applies its budget ceiling."""
    score = predict(profile, features(baseline, condition, quality_signals))
    thresholds = profile.get("streaming_thresholds") or {}
    threshold = thresholds.get(condition, 0.0)
    return score > 0 and score >= threshold, score
