"""Portable inference for a small classifier over frozen Light-MER features."""

import math


HEAD_VERSION = "light-mer-frozen-head-v1"
LABELS = ("negative", "neutral", "positive")
FEATURE_BLOCKS = ("audio", "visual", "text", "fused")


def design_vector(features, blocks, statistics):
    """Concatenate standardized observed vectors and one availability bit per block."""
    values, available = [], []
    for name in blocks:
        center, scale = statistics[name]["mean"], statistics[name]["scale"]
        vector = features.get(name)
        observed = vector is not None
        available.append(float(observed))
        if not observed:
            values.extend([0.0] * len(center))
            continue
        if len(vector) != len(center) or not all(math.isfinite(value) for value in vector):
            raise ValueError(f"Invalid frozen Light-MER feature block: {name}")
        values.extend((value - mean) / deviation for value, mean, deviation in
                      zip(vector, center, scale, strict=True))
    return [*values, *available]


def predict_head(features, profile):
    """Map one case's available frozen features to a three-class result."""
    if profile.get("version") != HEAD_VERSION or tuple(profile.get("labels", ())) != LABELS:
        raise ValueError("Invalid frozen Light-MER head profile")
    blocks = profile["blocks"]
    if not blocks or len(set(blocks)) != len(blocks) or not set(blocks) <= set(FEATURE_BLOCKS):
        raise ValueError("Unknown frozen Light-MER head feature blocks")
    if not features or not any(features.get(block) is not None for block in blocks):
        return {"label": None, "scores": None}
    vector = design_vector(features, blocks, profile["statistics"])
    logits = [bias + math.fsum(weight * value for weight, value in zip(weights, vector, strict=True))
              for weights, bias in zip(profile["coefficients"], profile["intercepts"], strict=True)]
    if len(logits) != len(LABELS) or not all(math.isfinite(value) for value in logits):
        raise ValueError("Invalid frozen Light-MER head output")
    peak = max(logits)
    exponentials = [math.exp(value - peak) for value in logits]
    total = math.fsum(exponentials)
    scores = {label: probability / total for label, probability in zip(LABELS, exponentials, strict=True)}
    return {"label": max(LABELS, key=scores.__getitem__), "scores": scores}
