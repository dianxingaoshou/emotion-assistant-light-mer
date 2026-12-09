"""Evidence-specific residual review for the audio-masked legacy classifier."""

from collections.abc import Mapping

import numpy as np

from emotion_assistant.light_mer_legacy_fusion import LABELS


VERSION = "light-mer-text-visual-repair-v1"
ARMS = ("text_only", "text_visual")
EVIDENCE_DIM = {"text": 22, "visual": 32}
RESIDUAL_DIM = {"text_only": 3, "text_visual": 9}


def softmax(logits):
    exp = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def _vector(data, shape):
    values = np.asarray(data, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite evidence with shape {shape}")
    return values


def _argmax(vector):
    return LABELS[int(np.argmax(vector))] if vector is not None else None


class EvidenceHeads:
    """Frozen probabilities learned independently from transcript and facial annotations."""

    def __init__(self, profiles):
        self.models = {}
        for name, size in EVIDENCE_DIM.items():
            profile = profiles[name]
            mean = _vector(profile["mean"], (size,))
            scale = _vector(profile["scale"], (size,))
            if np.any(scale <= 0):
                raise ValueError("Evidence normalization must be positive")
            self.models[name] = (mean, scale, _vector(profile["weight"], (len(LABELS), size)),
                                 _vector(profile["bias"], (len(LABELS),)))

    def scores(self, name, observation):
        values = observation.get(name)
        if values is None:
            return None
        mean, scale, weight, bias = self.models[name]
        standardized = np.clip((_vector(values, mean.shape) - mean) / scale, -6, 6)
        return softmax(weight @ standardized + bias)


def residual_features(text, visual, visual_quality, arm):
    verbal = (np.asarray(text) - 1 / 3) * 3
    if arm == "text_only":
        return verbal
    # The interaction vanishes when no reliable visual evidence was observed.
    image = (np.asarray(visual) - 1 / 3) * (3 * visual_quality) if visual is not None else np.zeros(3)
    return np.concatenate((verbal, image, verbal * image))


def anchor_logits(prediction):
    if prediction.get("status") != "ok" or prediction.get("label") not in LABELS:
        return None
    used = prediction.get("used_modalities", ())
    if not set(used) <= {"visual", "text"} or "text" not in used:
        return None
    scores = prediction.get("scores")
    if not isinstance(scores, Mapping) or set(scores) != set(LABELS):
        return None
    probabilities = _vector([scores[label] for label in LABELS], (len(LABELS),))
    if np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1.0, atol=1e-5):
        return None
    return np.log(probabilities.clip(1e-6, 1.0))


class TextVisualRepair:
    def __init__(self, profile):
        if profile.get("version") != VERSION:
            raise ValueError("Unsupported text and visual evidence profile")
        self.heads = EvidenceHeads(profile["heads"])
        self.residual = {arm: _vector(profile["residual"][arm], (width, len(LABELS)))
                         for arm, width in RESIDUAL_DIM.items()}

    def predict(self, condition, baseline_prediction, evidence, arm):
        """Leave the protected legacy decision in place unless observed evidence backs a revision."""
        if arm not in ARMS:
            raise ValueError("Unknown text and visual review arm")
        incumbent = baseline_prediction.get("label")
        result = {"label": incumbent, "scores": baseline_prediction.get("scores"), "reason": "outside_no_audio"}
        if condition != "no_audio":
            return result
        if incumbent == "neutral":
            return {**result, "reason": "protected_neutral"}
        offset = anchor_logits(baseline_prediction)
        if offset is None or not evidence:
            return {**result, "reason": "missing_anchor_or_evidence"}
        text = self.heads.scores("text", evidence)
        if text is None:
            return {**result, "reason": "missing_transcript_evidence"}
        visual = self.heads.scores("visual", evidence) if arm == "text_visual" else None
        quality = float(evidence.get("visual_quality", 0))
        if not 0 <= quality <= 1:
            raise ValueError("Visual quality must be in [0, 1]")
        if quality == 0:
            visual = None
        text_label, visual_label = _argmax(text), _argmax(visual)
        features = residual_features(text, visual, quality, arm)
        probabilities = softmax(offset + features @ self.residual[arm])
        proposed = _argmax(probabilities)
        result.update(text_scores=dict(zip(LABELS, text.tolist(), strict=True)),
                      visual_scores=dict(zip(LABELS, visual.tolist(), strict=True)) if visual is not None else None,
                      visual_quality=quality if visual is not None else 0.0, proposed=proposed)
        if proposed == incumbent:
            return {**result, "reason": "anchor_agreement"}
        if proposed == "neutral":
            if text_label != "neutral":
                return {**result, "reason": "transcript_does_not_support_neutral"}
            if incumbent == "positive" and arm == "text_visual" and visual_label != "neutral":
                return {**result, "reason": "positive_requires_visual_corroboration"}
        elif proposed not in {text_label, visual_label}:
            return {**result, "reason": "unsupported_polarity"}
        return {**result, "reason": "revised", "label": proposed,
                "scores": dict(zip(LABELS, probabilities.tolist(), strict=True))}
