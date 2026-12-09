import pytest

from emotion_assistant.light_mer_no_audio_review import VERSION, review_prediction


def prediction(negative, neutral, positive, *, seen=("visual", "text")):
    scores = {"negative": negative, "neutral": neutral, "positive": positive}
    return {"status": "ok", "used_modalities": list(seen), "scores": scores, "label": max(scores, key=scores.get)}


POLICY = {"version": VERSION, "direction": "neutral_only", "min_net_margin": 0.1}


@pytest.mark.parametrize("condition", ["complete", "no_visual", "no_text"])
def test_never_revises_other_input_conditions(condition):
    original = prediction(.5, .4, .1)
    auxiliary = prediction(.1, .8, .1)
    assert review_prediction(condition, original, auxiliary, POLICY)["label"] == "negative"


def test_keeps_all_old_neutrals_even_when_auxiliary_is_confident():
    original = prediction(.4, .41, .19)
    auxiliary = prediction(.99, .005, .005)
    assert review_prediction("no_audio", original, auxiliary, {**POLICY, "direction": "all"}) == {
        "label": "neutral", "reason": "protected_neutral", "evidence_margin": None,
    }


def test_neutral_revision_compares_same_two_labels_on_each_side():
    original = prediction(.5, .35, .15)
    auxiliary = prediction(.24, .6, .16)
    detail = review_prediction("no_audio", original, auxiliary, POLICY)
    assert detail["label"] == "neutral"
    assert detail["evidence_margin"] == pytest.approx(.21)
    assert review_prediction("no_audio", original, auxiliary, {**POLICY, "min_net_margin": .22})["label"] == "negative"


def test_requires_valid_audio_masked_evidence_and_an_enabled_policy():
    original = prediction(.5, .35, .15)
    valid = prediction(.1, .8, .1)
    leaked = prediction(.1, .8, .1, seen=("audio", "text"))
    assert review_prediction("no_audio", original, leaked, POLICY)["reason"] == "evidence_unavailable"
    assert review_prediction("no_audio", original, valid, {**POLICY, "min_net_margin": None})["reason"] == "policy_disabled"


def test_direction_is_fixed_by_the_policy():
    original = prediction(.45, .25, .3)
    auxiliary = prediction(.05, .15, .8)
    assert review_prediction("no_audio", original, auxiliary, POLICY)["reason"] == "direction_excluded"
    assert review_prediction("no_audio", original, auxiliary, {**POLICY, "direction": "all"})["label"] == "positive"
