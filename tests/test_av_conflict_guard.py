from copy import deepcopy

from emotion_assistant import av_conflict_guard as guard
from test_speaker_temporal_guard import example, scores


def policy(prefer_polar):
    return {"version": guard.VERSION, "family": "conflict", "outcomes": guard.OUTCOMES,
            "feature_names": guard.FEATURES["conflict"],
            "weights": [[0.] * len(guard.FEATURES["conflict"]) for _ in guard.OUTCOMES],
            "intercept": [0., 2. if prefer_polar else -2., 0.], "min_expected_gain": 0.}


def test_conflict_requires_argmax_neutral_voice():
    before, _, evidence, _ = example()
    assert guard.conflict_pattern(before, evidence) == "negative_face_neutral_voice"
    for window in evidence["windows"]:
        window["audio"] = scores(.10, .30, .60)
    assert guard.conflict_pattern(before, evidence) == "other"


def test_guard_compares_learned_outcomes_while_preserving_exact_base_scores():
    before, fixed, evidence, _ = example()
    revised = guard.review_conflict_prediction("no_text", before, fixed, evidence, policy(True))
    assert revised["label"] == "negative" and revised["scores"] == before["scores"]
    retained = guard.review_conflict_prediction("no_text", before, fixed, evidence, policy(False))
    assert retained["label"] == "neutral" and retained["scores"] == fixed["scores"]


def test_unconfirmed_faces_never_contribute():
    before, fixed, evidence, _ = example()
    unavailable = deepcopy(evidence)
    unavailable["speaker_sync"] = {"status": "inconclusive", "confirmed_track": None}
    vector, _ = guard.features(before, fixed, unavailable, "conflict")
    assert guard.expert_features(vector, "face") is None
    assert guard.expert_features(vector, "voice") is not None
    for window in unavailable["windows"]:
        window["audio"] = None
    result = guard.review_conflict_prediction("no_text", before, fixed, unavailable, policy(True))
    assert result["reason"] == "no_observed_temporal_evidence"
    assert result["label"] == "neutral"


def test_other_three_conditions_keep_the_incumbent():
    before, fixed, evidence, _ = example()
    for condition in ("complete", "no_visual", "no_audio"):
        result = guard.review_conflict_prediction(condition, before, fixed, evidence, policy(True))
        assert result["label"] == fixed["label"] and result["scores"] == fixed["scores"]
