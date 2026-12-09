"""Compare the expected benefit and harm of overriding neutral protection."""

from collections.abc import Mapping
from math import exp, fsum, isfinite

from emotion_assistant import temporal_neutral_guard as temporal


VERSION = "av-conflict-guard-v1"
OUTCOMES = ("preserve_neutral", "restore_polar", "neither")
MODAL_FEATURES = ("count", "quality", "margin_mean", "margin_min", "margin_max",
                  "adjacent_neutral", "adjacent_polar")
ANCHOR_FEATURES = ("negative_anchor", "unguarded_margin", "guarded_margin")
CONFLICT_FEATURES = ("aligned_agreement", "aligned_voice_neutral", "aligned_face_neutral",
                     "quality_difference", "relative_margin")
EXPERT_FEATURES = ("voice_expected_gain", "voice_neither", "face_expected_gain", "face_neither")
ADDITIVE_FEATURES = (*ANCHOR_FEATURES,
                     *(f"{modality}_{name}" for modality in ("voice", "face") for name in MODAL_FEATURES))
FEATURES = {"additive": ADDITIVE_FEATURES, "conflict": (*ADDITIVE_FEATURES, *CONFLICT_FEATURES),
            "experts": (*ADDITIVE_FEATURES, *CONFLICT_FEATURES, *EXPERT_FEATURES)}


def observed_windows(evidence, label):
    windows = temporal._windows(evidence)
    if windows is None:
        return [], []
    sync = evidence.get("speaker_sync")
    track = sync.get("confirmed_track") if isinstance(sync, Mapping) and sync.get("status") == "confirmed" else None
    audio, visual = [], []
    for window in windows:
        audio_quality = window.get("audio_quality")
        audio_margin = temporal._margin(window.get("audio"), label, audio_quality)
        audio.append(None if audio_margin is None else (audio_margin, audio_quality))
        info = window.get("visual_info")
        verified = (type(track) is int and isinstance(info, Mapping) and info.get("status") == "available"
                    and info.get("speaker_track") == track)
        visual_quality = window.get("visual_quality")
        visual_margin = temporal._margin(window.get("visual"), label, visual_quality) if verified else None
        visual.append(None if visual_margin is None else (visual_margin, visual_quality))
    return audio, visual


def _summarize(values):
    present = [item for item in values if item is not None]
    if not present:
        return [0.] * len(MODAL_FEATURES)
    evidence = [item[0] for item in present]
    adjacent = [(left[0], right[0]) for left, right in zip(values, values[1:])
                if left is not None and right is not None]
    return [len(present) / len(values), fsum(item[1] for item in present) / len(present),
            fsum(evidence) / len(evidence), min(evidence), max(evidence),
            max((min(-a, -b) for a, b in adjacent), default=0.),
            max((min(a, b) for a, b in adjacent), default=0.)]


def conflict_pattern(unguarded, evidence):
    label = unguarded.get("label")
    if label not in ("negative", "positive"):
        return "other"
    voice, face = observed_windows(evidence, label)
    if not any(voice) or not any(face):
        return "no_audio_or_face"

    def pooled_label(modality, valid):
        windows = temporal._windows(evidence)
        totals = {name: fsum(window[modality][name] * item[1]
                             for window, item in zip(windows, valid, strict=True) if item is not None)
                  for name in ("negative", "neutral", "positive")}
        largest = max(totals, key=totals.get)
        return largest if list(totals.values()).count(totals[largest]) == 1 else None

    if pooled_label("audio", voice) == "neutral" and pooled_label("visual", face) == "negative":
        return "negative_face_neutral_voice"
    return "other"


def features(unguarded, guarded, evidence, family, *, omit=None):
    if not temporal.is_eligible(unguarded, guarded):
        return None, "no_protection_disagreement"
    label = unguarded["label"]
    before = temporal._margin(unguarded["scores"], label)
    after = temporal._margin(guarded["scores"], label)
    if before is None or after is None:
        return None, "invalid_anchor_scores"
    voice, face = observed_windows(evidence, label)
    if omit == "voice":
        voice = [None] * len(voice)
    if omit == "face":
        face = [None] * len(face)
    if not any(voice) and not any(face):
        return None, "no_observed_temporal_evidence"
    voice_summary, face_summary = _summarize(voice), _summarize(face)
    vector = [float(label == "negative"), before, after, *voice_summary, *face_summary]
    if family != "additive":
        aligned = [(a[0], v[0]) for a, v in zip(voice, face, strict=True) if a is not None and v is not None]
        same = max((min(a, v) for a, v in aligned), default=0.)
        audio_neutral = max((max(0., min(-a, v)) for a, v in aligned), default=0.)
        face_neutral = max((max(0., min(a, -v)) for a, v in aligned), default=0.)
        vector.extend([same, audio_neutral, face_neutral, voice_summary[1] - face_summary[1],
                       voice_summary[2] - face_summary[2]])
    return vector, None


def validate_policy(policy):
    family = policy.get("family")
    if (policy.get("version") != VERSION or family not in FEATURES
            or tuple(policy.get("feature_names", ())) != FEATURES[family]
            or tuple(policy.get("outcomes", ())) != OUTCOMES):
        raise ValueError("Unknown audio-visual conflict policy")
    _validate_classifier(policy, len(FEATURES[family]))
    margin = policy["min_expected_gain"]
    if margin is not None and not 0 <= margin <= 1:
        raise ValueError("Invalid conflict model or abstention rule")
    if family == "experts":
        if set(policy["experts"]) != {"voice", "face"}:
            raise ValueError("Invalid paired evidence experts")
        for expert in policy["experts"].values():
            _validate_classifier(expert, len(MODAL_FEATURES) + 1)


def _validate_classifier(model, size):
    weights, intercept = model["weights"], model["intercept"]
    if (len(weights) != 3 or len(intercept) != 3 or any(len(row) != size for row in weights)
            or any(not isfinite(value) for row in (*weights, intercept) for value in row)):
        raise ValueError("Invalid model coefficients")


def probabilities(vector, policy):
    logits = [intercept + fsum(w * x for w, x in zip(weights, vector, strict=True))
              for intercept, weights in zip(policy["intercept"], policy["weights"], strict=True)]
    peak = max(logits)
    scores = [exp(value - peak) for value in logits]
    mass = fsum(scores)
    return dict(zip(OUTCOMES, (value / mass for value in scores), strict=True))


def expert_features(vector, modality):
    offset = len(ANCHOR_FEATURES) + (len(MODAL_FEATURES) if modality == "face" else 0)
    if vector[offset] == 0.:
        return None
    return [vector[0], *vector[offset:offset + len(MODAL_FEATURES)]]


def with_experts(vector, experts):
    added, individual = [], {}
    for modality in ("voice", "face"):
        inputs = expert_features(vector, modality)
        if inputs is None:
            added.extend((0., 0.))
            individual[modality] = None
            continue
        estimate = probabilities(inputs, experts[modality])
        added.extend((estimate["restore_polar"] - estimate["preserve_neutral"], estimate["neither"]))
        individual[modality] = estimate
    return [*vector, *added], individual


def review_conflict_prediction(condition, unguarded, guarded, evidence, policy):
    result = {"label": guarded.get("label"), "scores": guarded.get("scores"), "reason": "outside_no_text"}
    if condition != "no_text":
        return result
    validate_policy(policy)
    family = policy["family"]
    vector, reason = features(unguarded, guarded, evidence, family)
    if vector is None:
        return {**result, "reason": reason}
    individual = None
    if family == "experts":
        vector, individual = with_experts(vector, policy["experts"])
    predicted = probabilities(vector, policy)
    net = predicted["restore_polar"] - predicted["preserve_neutral"]
    diagnostics = {"outcome_probabilities": predicted, "expected_gain": net,
                   "conflict_pattern": conflict_pattern(unguarded, evidence)}
    if individual is not None:
        diagnostics["expert_probabilities"] = individual
    margin = policy["min_expected_gain"]
    if margin is not None and net > margin:
        return {"label": unguarded["label"], "scores": unguarded["scores"],
                "reason": "restore_supported_polar", **diagnostics}
    return {**result, "reason": "preserve_neutral", **diagnostics}
