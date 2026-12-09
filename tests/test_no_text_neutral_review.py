import pytest

from emotion_assistant import no_text_neutral_review as review


def prediction(negative, neutral, positive, modalities):
    scores = {"negative": negative, "neutral": neutral, "positive": positive}
    return {"status": "ok", "scores": scores, "label": max(scores, key=scores.get), "used_modalities": modalities}


POLICY = {"version": review.VERSION, "feature_names": review.FEATURES, "coefficients": [1., 1., 1., 1.],
          "intercept": 0., "probability_threshold": .6}
ANCHOR = prediction(.49, .43, .08, ["audio", "visual"])
VIEWS = {"av": prediction(.12, .83, .05, ["audio", "visual"]),
         "audio": prediction(.2, .71, .09, ["audio"]),
         "visual": prediction(.3, .6, .1, ["visual"])}


@pytest.mark.parametrize("condition", ["complete", "no_visual", "no_audio"])
def test_review_does_not_apply_to_other_conditions(condition):
    assert review.review_prediction(condition, ANCHOR, VIEWS, POLICY)["scores"] == ANCHOR["scores"]


def test_empty_or_text_bearing_view_cannot_sway_the_old_class():
    invalid = {**VIEWS, "audio": {**VIEWS["audio"], "used_modalities": ["audio", "text"]}}
    answer = review.review_prediction("no_text", ANCHOR, invalid, POLICY)
    assert answer["label"] == ANCHOR["label"] and answer["reason"] == "unavailable_audio_or_visual_probe"


def test_only_corroborated_neutral_can_raise_the_old_neutral_score():
    result = review.review_prediction("no_text", ANCHOR, VIEWS, POLICY)
    assert result["label"] == "neutral"
    assert max(result["scores"], key=result["scores"].get) == "neutral"
    assert result["scores"]["neutral"] > ANCHOR["scores"]["neutral"]
    assert result["scores"]["negative"] / result["scores"]["positive"] == pytest.approx(.49 / .08)
    old_neutral = prediction(.2, .75, .05, ["audio", "visual"])
    assert review.review_prediction("no_text", old_neutral, VIEWS, POLICY)["reason"] == "protected_neutral"


def test_polar_audio_and_visual_conflict_is_insufficient_for_a_neutral_rescue():
    conflicting = {**VIEWS, "audio": prediction(.7, .2, .1, ["audio"]),
                   "visual": prediction(.05, .25, .7, ["visual"])}
    assert review.review_prediction("no_text", ANCHOR, conflicting, POLICY)["reason"] == "no_isolated_neutral_vote"
