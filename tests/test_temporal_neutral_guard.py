import pytest

from emotion_assistant import temporal_neutral_guard as guard


def scores(negative, neutral, positive):
    return {"negative": negative, "neutral": neutral, "positive": positive}


def prediction(label, probabilities):
    return {"status": "ok", "label": label, "scores": probabilities, "used_modalities": ["audio", "visual"]}


BLEND = prediction("negative", scores(.62, .28, .10))
OLD = prediction("neutral", scores(.43, .50, .07))
POLAR = scores(.67, .25, .08)
NEUTRAL = scores(.14, .79, .07)


def evidence(*audio):
    return {"windows": [{"start_s": i, "end_s": i + 1, "audio": value, "audio_quality": .8,
                         "visual": None, "visual_quality": 0.} for i, value in enumerate(audio)]}


def policy(mode):
    names = guard.FEATURES[mode]
    return {"version": guard.VERSION, "mode": mode, "feature_names": names,
            "coefficients": [0.]*len(names), "intercept": 2., "probability_threshold": .75}


def test_temporal_policy_distinguishes_recurrence_from_the_same_pooled_evidence():
    consecutive = evidence(POLAR, POLAR, NEUTRAL)
    isolated = evidence(POLAR, NEUTRAL, POLAR)
    assert guard.evidence_features(BLEND, OLD, consecutive, "static")[0] == pytest.approx(
        guard.evidence_features(BLEND, OLD, isolated, "static")[0])
    assert guard.review_prediction("no_text", BLEND, OLD, consecutive, policy("temporal"))["scores"] == BLEND["scores"]
    assert guard.review_prediction("no_text", BLEND, OLD, isolated, policy("temporal"))["reason"] == "no_recurring_polar_evidence"


def test_missing_or_nonadjacent_windows_leave_neutral_protection_in_place():
    windows = evidence(POLAR, None, POLAR)
    assert guard.review_prediction("no_text", BLEND, OLD, windows, policy("temporal"))["scores"] == OLD["scores"]


@pytest.mark.parametrize("condition", ["complete", "no_audio", "no_visual"])
def test_temporal_review_never_applies_to_other_conditions(condition):
    assert guard.review_prediction(condition, BLEND, OLD, evidence(POLAR, POLAR, POLAR), policy("temporal"))["label"] == "neutral"


def test_temporal_policy_never_revises_established_labels():
    answer = guard.review_prediction("no_text", BLEND, BLEND, evidence(POLAR, POLAR, POLAR), policy("temporal"))
    assert answer["reason"] == "no_protection_disagreement"
    assert answer["scores"] == BLEND["scores"]
