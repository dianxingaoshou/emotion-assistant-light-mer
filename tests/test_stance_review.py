import pytest

from emotion_assistant import stance_review as review


POLICY = {"version": review.VERSION, "neutral_log_odds_bonus": 1.0}
ANCHOR = {"status": "ok", "label": "negative", "used_modalities": ["text", "visual"],
          "scores": {"negative": .60, "neutral": .30, "positive": .10}}
STATEMENT = {"event": "negative", "stance": "neutral", "kind": "report", "event_quote": "停电",
             "stance_quote": "今天停电了"}


def test_event_polarity_does_not_reverse_grounded_neutral_support():
    semantics = review.validate_semantics(STATEMENT, "今天停电了")
    revised = review.review_prediction("no_audio", ANCHOR, semantics, POLICY)
    assert revised["label"] == "neutral"
    assert revised["scores"]["neutral"] > ANCHOR["scores"]["neutral"]
    assert revised["scores"]["positive"] / revised["scores"]["negative"] == pytest.approx(1 / 6)
    assert review.review_prediction("no_audio", ANCHOR, {**semantics, "event": "positive"}, POLICY) == revised


@pytest.mark.parametrize("label", ["positive", "neutral"])
def test_protected_old_results_cannot_be_changed(label):
    old = {**ANCHOR, "label": label}
    result = review.review_prediction("no_audio", old, {**STATEMENT, "status": "ok"}, POLICY)
    assert result["label"] == label
    assert result["scores"] == old["scores"]


@pytest.mark.parametrize("condition", ["complete", "no_text", "no_visual"])
def test_only_missing_audio_uses_the_review(condition):
    result = review.review_prediction(condition, ANCHOR, {**STATEMENT, "status": "ok"}, POLICY)
    assert result["scores"] == ANCHOR["scores"] and result["reason"] == "outside_no_audio"


def test_requires_grounded_quote_and_never_uses_unverified_face():
    assert review.validate_semantics({**STATEMENT, "stance_quote": "也许是"}, "今天停电了")["status"] == "invalid_response"
    semantics = review.validate_semantics(STATEMENT, "今天停电了")
    face = {"speaker_confirmed": False, "speaker_status": "no_verified_track", "label": "negative"}
    assert review.review_prediction("no_audio", ANCHOR, semantics, POLICY, face)["label"] == "neutral"
    confirmed = {**face, "speaker_confirmed": True, "speaker_status": "verified_target_speaker"}
    assert review.review_prediction("no_audio", ANCHOR, semantics, POLICY, confirmed)["label"] == "negative"
