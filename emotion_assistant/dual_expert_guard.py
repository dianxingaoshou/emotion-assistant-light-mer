"""Use human-supervised acoustic and face experts to arbitrate neutral protection."""

from collections.abc import Mapping
from math import exp, fsum, isfinite

from emotion_assistant import temporal_neutral_guard as temporal


VERSION = "dual-modal-supervised-experts-v1"
LABELS = ("negative", "neutral", "positive")
OUTCOMES = ("keep_neutral", "restore_polar", "neither")
MODALITIES = ("audio", "visual")
MODAL_FEATURES = ("usable_fraction", "mean_quality", "minimum_quality",
                  *(f"{label}_{stat}" for label in LABELS
                    for stat in ("mean", "min", "max", "vote_share", "recurrence")))
EVIDENCE_FEATURES = ("negative_proposal",
                     *(f"{modality}_{name}" for modality in MODALITIES
                       for name in ("coverage", "quality", "expert_polar", "expert_neutral", "raw_margin",
                                    "raw_neutral_recurrence")),
                     "polar_agreement", "neutral_agreement", "voice_neutral_face_polar", "face_neutral_voice_polar")
ANCHOR_FEATURES = ("score_margin_before_protection", "score_margin_after_protection")
ROUTER_FEATURES = {"experts_only": EVIDENCE_FEATURES,
                   "experts_and_anchors": (*EVIDENCE_FEATURES, *ANCHOR_FEATURES)}


def modal_vector(evidence, modality):
    """Describe one modality. Unverified facial observations never enter the face expert."""
    windows = temporal._windows(evidence)
    if windows is None:
        return None
    speaker = evidence.get("speaker_sync")
    track = (speaker.get("confirmed_track") if isinstance(speaker, Mapping)
             and speaker.get("status") == "confirmed" else None)
    seen = []
    for window in windows:
        if modality == "visual":
            info = window.get("visual_info")
            if (type(track) is not int or not isinstance(info, Mapping) or info.get("status") != "available"
                    or info.get("speaker_track") != track):
                seen.append(None)
                continue
        scores, quality = window.get(modality), window.get(modality + "_quality")
        valid = temporal._margin(scores, "negative", quality) is not None
        seen.append((scores, quality) if valid else None)
    valid = [item for item in seen if item is not None]
    if not valid:
        return None
    total_quality = fsum(item[1] for item in valid)
    result = [len(valid) / len(windows), total_quality / len(valid), min(item[1] for item in valid)]
    for label in LABELS:
        values = [scores[label] for scores, _ in valid]
        share = sum(scores[label] > max(scores[other] for other in LABELS if other != label)
                    for scores, _ in valid) / len(valid)
        margins = []
        for item in seen:
            value = None
            if item is not None:
                scores, quality = item
                value = quality * (scores[label] - max(scores[other] for other in LABELS if other != label))
            margins.append(value)
        result.extend((fsum(value * item[1] for value, item in zip(values, valid, strict=True)) / total_quality,
                       min(values), max(values), share, temporal._persistent(margins) or 0.))
    return result


def _validate_head(model, size):
    weights, intercept = model["weights"], model["intercept"]
    if (len(weights) != 3 or len(intercept) != 3 or any(len(row) != size for row in weights)
            or any(not isfinite(x) for row in (*weights, intercept) for x in row)):
        raise ValueError("Invalid dual-expert classifier")


def validate_policy(policy):
    if (policy.get("version") != VERSION or tuple(policy.get("labels", ())) != LABELS
            or tuple(policy.get("outcomes", ())) != OUTCOMES or set(policy.get("experts", ())) != set(MODALITIES)):
        raise ValueError("Unknown dual-expert policy")
    for expert in policy["experts"].values():
        if tuple(expert["feature_names"]) != MODAL_FEATURES:
            raise ValueError("Unexpected unimodal input")
        _validate_head(expert, len(MODAL_FEATURES))
    router = policy["router"]
    if (router["family"] not in ROUTER_FEATURES or tuple(router["feature_names"]) != ROUTER_FEATURES[router["family"]]
            or type(router["preserve_unanimous_neutral"]) is not bool):
        raise ValueError("Unknown dual-expert router")
    _validate_head(router, len(router["feature_names"]))
    floor = router["min_expected_gain"]
    if floor is not None and not 0 <= floor <= 1:
        raise ValueError("Invalid expected-gain floor")


def probabilities(vector, model, labels):
    logits = [bias + fsum(weight * x for weight, x in zip(row, vector, strict=True))
              for bias, row in zip(model["intercept"], model["weights"], strict=True)]
    peak = max(logits)
    scores = [exp(value - peak) for value in logits]
    mass = fsum(scores)
    return dict(zip(labels, (value / mass for value in scores), strict=True))


def individual_predictions(evidence, experts):
    observations = {}
    for modality in MODALITIES:
        vector = modal_vector(evidence, modality)
        if vector is None:
            observations[modality] = None
            continue
        if experts is None:
            estimated = {label: vector[MODAL_FEATURES.index(f"{label}_mean")] for label in LABELS}
        else:
            estimated = probabilities(vector, experts[modality], LABELS)
        observations[modality] = vector, estimated
    return observations


def _modal_gate_features(observation, label):
    if observation is None:
        return [0.] * 6, None
    vector, estimates = observation
    polar = MODAL_FEATURES.index(f"{label}_mean")
    neutral = MODAL_FEATURES.index("neutral_mean")
    return ([vector[0], vector[1], estimates[label], estimates["neutral"], vector[polar] - vector[neutral],
             vector[MODAL_FEATURES.index("neutral_recurrence")]], estimates[label] - estimates["neutral"])


def router_features(unguarded, guarded, observations, family):
    label = unguarded["label"]
    audio, voice = _modal_gate_features(observations["audio"], label)
    visual, face = _modal_gate_features(observations["visual"], label)
    if voice is None and face is None:
        return None
    interaction = ([min(voice, face), min(-voice, -face), min(-voice, face), min(-face, voice)]
                   if voice is not None and face is not None else [0.] * 4)
    vector = [float(label == "negative"), *audio, *visual, *interaction]
    if family == "experts_and_anchors":
        before = temporal._margin(unguarded["scores"], label)
        after = temporal._margin(guarded["scores"], label)
        if before is None or after is None:
            return None
        vector.extend((before, after))
    return vector


def unanimous_neutral(observations):
    return all(item is not None and item[1]["neutral"] > max(item[1]["negative"], item[1]["positive"])
               for item in observations.values())


def review_dual_expert_prediction(condition, unguarded, guarded, evidence, policy):
    result = {"label": guarded.get("label"), "scores": guarded.get("scores"), "reason": "outside_no_text"}
    if condition != "no_text":
        return result
    if not temporal.is_eligible(unguarded, guarded):
        return {**result, "reason": "no_protection_disagreement"}
    observations = individual_predictions(evidence, policy["experts"])
    router = policy["router"]
    vector = router_features(unguarded, guarded, observations, router["family"])
    if vector is None:
        return {**result, "reason": "no_supervised_expert_evidence"}
    diagnostics = {"modal_predictions": {modality: item[1] if item else None
                                         for modality, item in observations.items()}}
    if router["preserve_unanimous_neutral"] and unanimous_neutral(observations):
        return {**result, **diagnostics, "reason": "both_experts_neutral"}
    distribution = probabilities(vector, router, OUTCOMES)
    gain = distribution["restore_polar"] - distribution["keep_neutral"]
    diagnostics.update(outcome_probabilities=distribution, expected_gain=gain)
    floor = router["min_expected_gain"]
    if floor is not None and gain > floor:
        return {"label": unguarded["label"], "scores": unguarded["scores"],
                "reason": "restore_supported_polar", **diagnostics}
    return {**result, "reason": "keep_neutral", **diagnostics}
