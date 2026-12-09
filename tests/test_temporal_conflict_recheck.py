from copy import deepcopy

from emotion_assistant import temporal_conflict_recheck as recheck
from emotion_assistant import temporal_neutral_guard as temporal
from test_speaker_temporal_guard import example, scores


def policy():
    prior = {"version": temporal.VERSION, "mode": "temporal", "feature_names": temporal.TEMPORAL_FEATURES,
             "intercept": 0., "coefficients": [0., 0., 0., 1., 0., 1., 0.],
             "probability_threshold": .6}
    return {"version": recheck.VERSION, "prior_temporal": prior,
            "veto": {"pattern": "two_windows", "margin": .1, "require_matching_face_window": True},
            "recovery_margin": None}


def test_neutral_voice_checks_existing_face_dependent_negative_override():
    before, fixed, evidence, _ = example()
    profile = policy()
    recheck.validate_policy(profile)
    old = temporal.review_prediction("no_text", before, fixed, evidence, profile["prior_temporal"])
    assert old["label"] == "negative"
    checked = recheck.review_prediction("no_text", before, fixed, old, evidence, profile)
    assert checked == {"label": "neutral", "scores": fixed["scores"], "reason": "face_dependent_with_neutral_voice"}
    for window in evidence["windows"][:2]:
        window["audio"] = None
    assert recheck.review_prediction("no_text", before, fixed, old, evidence, profile)["label"] == "negative"


def test_one_discrepant_window_or_changing_face_retains_the_prior_decision():
    before, fixed, evidence, _ = example()
    profile = policy()
    old = temporal.review_prediction("no_text", before, fixed, evidence, profile["prior_temporal"])
    profile["veto"]["max_face_margin_span"] = .15
    evidence["windows"][0]["visual"] = scores(.95, .04, .01)
    assert recheck.review_prediction("no_text", before, fixed, old, evidence, profile)["label"] == old["label"]


def test_recovery_requires_two_adjacent_windows_from_the_verified_track():
    before, fixed, evidence, _ = example()
    profile = {**policy(), "recovery_margin": .10}
    original, synchronized = deepcopy(evidence), deepcopy(evidence)
    for window in original["windows"]:
        window["audio"] = scores(.8, .1, .1)
    chosen = recheck.review_prediction("no_text", before, fixed, fixed, original, profile,
                                       speaker_probe=synchronized)
    assert (chosen["label"], chosen["reason"]) == ("negative", "recurrent_confirmed_joint_negative")
    synchronized["windows"][1]["visual_info"]["speaker_track"] = 4
    chosen = recheck.review_prediction("no_text", before, fixed, fixed, original, profile,
                                       speaker_probe=synchronized)
    assert chosen["label"] == "neutral"


def test_positive_decisions_and_other_masks_use_the_prior_exact_scores():
    before, fixed, evidence, _ = example()
    profile = policy()
    positive = {**before, "label": "positive", "scores": scores(.1, .3, .6)}
    checked = recheck.review_prediction("no_text", positive, fixed, positive, evidence, profile)
    assert (checked["label"], checked["scores"]) == ("positive", positive["scores"])
    for mask in ("complete", "no_visual", "no_audio"):
        checked = recheck.review_prediction(mask, before, fixed, fixed, evidence, profile)
        assert (checked["label"], checked["scores"]) == (fixed["label"], fixed["scores"])
