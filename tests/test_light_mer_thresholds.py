import pytest

from emotion_assistant.light_mer_thresholds import (
    accept_debiased_override,
    debias_review,
    override_features,
    review_override_allowed,
    should_review,
    trigger_features,
)


BASE = {"status": "ok", "label": "negative", "scores": {"negative": .55, "neutral": .35, "positive": .10},
        "raw_label_probability": 0.0, "used_modalities": ["text", "audio"],
        "media_preparation": {"decoded_frames": 0, "face_frames": 0}}
REVIEW = {"status": "ok", "label": "positive", "scores": {"negative": .10, "neutral": .10, "positive": .70, "abstain": .10},
          "options_mass": 0.0, "seen": ["text", "audio"]}


def test_gate_uses_zero_mass_and_distinguishes_missing_visual_from_zero_face_coverage():
    assert trigger_features(BASE)["face_coverage"] is None
    assert not should_review(BASE, {"trigger": {"max_face_coverage": .10}})
    failed_visual = {**BASE, "media_preparation": {"decoded_frames": 4, "face_frames": 0}}
    assert trigger_features(failed_visual)["face_coverage"] == 0.0
    assert should_review(failed_visual, {"trigger": {"max_face_coverage": 0.0}})
    assert should_review(BASE, {"trigger": {"max_label_mass": 0.0}})
    assert not should_review(BASE, {"trigger": {"max_margin": 0.1}})
    assert should_review(BASE, {"trigger": {"max_margin": 0.3}})


def test_refusal_requires_remaining_evidence_and_independent_opt_in():
    refusal = {**BASE, "status": "insufficient_evidence", "label": None, "scores": None}
    assert not should_review(refusal, {"trigger": {"max_label_mass": 1}})
    assert should_review(refusal, {"trigger": {"review_refusal": True}})
    assert not should_review({**refusal, "used_modalities": []}, {"trigger": {"review_refusal": True}})
    assert not should_review({**refusal, "status": "timeout"}, {"trigger": {"review_refusal": True}})
    assert not review_override_allowed(refusal, REVIEW, {})
    assert review_override_allowed(refusal, REVIEW, {"override": {"allow_refusal": True}})
    assert not review_override_allowed(refusal, REVIEW, {
        "override": {"allow_refusal": True, "min_disagreement": 0.1}})


def test_output_requires_valid_reviewer_and_only_original_modalities():
    assert review_override_allowed(BASE, REVIEW, {})
    for status in ("timeout", "timeout_replayed", "abstain", "error", "warming", "busy", "cancelled"):
        assert not review_override_allowed(BASE, {**REVIEW, "status": status}, {})
    assert not review_override_allowed(BASE, {**REVIEW, "seen": ["visual"]}, {})
    assert not review_override_allowed(BASE, {**REVIEW, "seen": []}, {})
    assert not review_override_allowed(BASE, {**REVIEW, "seen": ["text"]}, {
        "override": {"require_same_evidence": True}})
    assert not review_override_allowed(BASE, {**REVIEW, "label": "negative"}, {})


def test_override_thresholds_are_independent_and_abstention_consumes_probability():
    features = override_features(BASE, REVIEW)
    assert features["review_confidence"] == pytest.approx(.7)
    assert features["review_margin"] == pytest.approx(.6)
    assert features["disagreement"] == pytest.approx(.7 / .9 - .10)
    assert review_override_allowed(BASE, REVIEW, {
        "override": {"min_confidence": .65, "min_margin": .55, "min_label_mass": 0,
                     "min_disagreement": .6}})
    for settings in ({"min_confidence": .8}, {"min_margin": .7}, {"min_label_mass": .1}, {"min_disagreement": .8}):
        assert not review_override_allowed(BASE, REVIEW, {"override": settings})
    tied_abstention = {**REVIEW, "scores": {"negative": .1, "neutral": .1, "positive": .4, "abstain": .4}}
    assert not review_override_allowed(BASE, tied_abstention, {})


def test_prior_adjustment_is_bounded_and_keeps_abstention_and_metadata():
    raw = {**REVIEW, "scores": {"negative": .15, "neutral": .25, "positive": .5, "abstain": .1}, "seconds": .28}
    priors = {"negative": .05, "neutral": .15, "positive": .8}
    identity = debias_review(raw, priors, strength=0)
    assert identity == raw
    corrected = debias_review(raw, priors, strength=1, max_log_shift=5)
    assert corrected.keys() == raw.keys() and corrected["seconds"] == .28
    assert corrected["label"] == "negative" and raw["label"] == "positive"
    assert corrected["scores"]["abstain"] == .1
    assert sum(corrected["scores"].values()) == pytest.approx(1.0)
    ratio = corrected["scores"]["negative"] / corrected["scores"]["positive"]
    assert ratio == pytest.approx((.15 / .05) / (.5 / .8))
    assert debias_review(raw, priors, strength=1, max_log_shift=.1)["label"] == "positive"
    with pytest.raises(ValueError, match="positive mass"):
        debias_review(raw, {**priors, "negative": 0}, strength=1)


def test_calibration_does_not_revive_abstention_and_can_veto_a_prior_winner():
    priors = {"negative": .10, "neutral": .19, "positive": .36}
    raw = {**REVIEW, "scores": {**priors, "abstain": .35}}
    calibrated = debias_review(raw, priors, strength=1)
    assert calibrated["status"] == "abstain" and calibrated["label"] is None
    assert calibrated["scores"]["abstain"] == raw["scores"]["abstain"]
    for status in ("abstain", "timeout", "error", "cancelled"):
        prior_result = {**raw, "status": status, "label": None}
        assert debias_review(prior_result, priors, strength=1) == prior_result
        assert not accept_debiased_override(BASE, prior_result, REVIEW, {})


def test_debiased_override_requires_support_from_raw_and_adjusted_probabilities():
    original = {**BASE, "label": "positive", "scores": {"negative": .1, "neutral": .2, "positive": .7}}
    raw = {**REVIEW, "scores": {"negative": .15, "neutral": .25, "positive": .5, "abstain": .1}}
    calibrated = debias_review(raw, {"negative": .05, "neutral": .15, "positive": .8}, strength=1)
    assert calibrated["label"] == "negative"
    assert accept_debiased_override(original, raw, calibrated, {
        "override": {"min_margin": .2, "min_raw_candidate_score": .15, "min_pair_gain": .4,
                     "min_raw_pair_gain_for_polar_flip": -.4, "min_raw_pair_gain_for_neutral_change": .9}})
    assert not accept_debiased_override(original, raw, calibrated, {"override": {"min_raw_candidate_score": .2}})
    assert not accept_debiased_override(original, raw, calibrated, {"override": {"min_margin": .3}})
    assert not accept_debiased_override(original, raw, calibrated, {"override": {"min_pair_gain": .5}})
    assert not accept_debiased_override(original, raw, calibrated, {
        "override": {"min_raw_pair_gain_for_polar_flip": -.2}})
    neutral = {**original, "label": "neutral"}
    assert accept_debiased_override(neutral, raw, calibrated, {
        "override": {"min_raw_pair_gain_for_polar_flip": .9, "min_raw_pair_gain_for_neutral_change": -.11}})
    assert not accept_debiased_override(neutral, raw, calibrated, {
        "override": {"min_raw_pair_gain_for_neutral_change": -.09}})
    assert not accept_debiased_override(original, raw, {**calibrated, "seen": ["text"]}, {})
    assert not accept_debiased_override(original, raw, {**calibrated, "options_mass": .9}, {
        "override": {"min_label_mass": .5}})
