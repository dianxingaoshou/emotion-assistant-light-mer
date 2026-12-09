from copy import deepcopy

from emotion_assistant import speaker_temporal_guard as speaker
from emotion_assistant import temporal_neutral_guard as temporal


def scores(negative, neutral, positive):
    return dict(negative=negative, neutral=neutral, positive=positive)


def example():
    before = dict(status="ok", label="negative", used_modalities=["audio", "visual"], scores=scores(.6, .3, .1))
    fixed = dict(status="ok", label="neutral", used_modalities=["audio", "visual"], scores=scores(.3, .6, .1))
    windows = [
        {"start_s": index, "end_s": index + 1., "audio": scores(.1, .8, .1),
         "visual": scores(.7, .2, .1), "audio_quality": .8, "visual_quality": .8,
         "visual_info": {"status": "available", "speaker_track": 2}}
        for index in range(3)
    ]
    evidence = {"speaker_sync": {"status": "confirmed", "confirmed_track": 2}, "windows": windows}
    profile = {"version": temporal.VERSION, "mode": "temporal", "coefficients": [0.] * 7,
               "intercept": 2., "feature_names": temporal.TEMPORAL_FEATURES, "probability_threshold": .5}
    return before, fixed, evidence, profile


def test_confirmed_track_can_supply_consecutive_expressions():
    before, fixed, evidence, profile = example()
    result = speaker.review_speaker_prediction("no_text", before, fixed, evidence, profile)
    assert result["label"] == before["label"]
    assert result["scores"] == before["scores"]


def test_uncertain_track_or_wrong_face_retains_neutral():
    before, fixed, evidence, profile = example()
    uncertain = {**evidence, "speaker_sync": {"status": "inconclusive", "confirmed_track": None}}
    wrong = deepcopy(evidence)
    wrong["windows"][1]["visual_info"]["speaker_track"] = 3
    for probe, reason in [(uncertain, "unconfirmed_speaker"), (wrong, "unverified_speaker_expression")]:
        assert speaker.review_speaker_prediction("no_text", before, fixed, probe, profile) == {
            "label": fixed["label"], "scores": fixed["scores"], "reason": reason,
        }


def test_audio_neutral_veto_and_other_masks_preserve_fixed_decision():
    before, fixed, evidence, profile = example()
    profile["acoustic_neutral_veto"] = True
    result = speaker.review_speaker_prediction("no_text", before, fixed, evidence, profile)
    assert result["reason"] == "recurring_acoustic_neutral"
    for condition in ("complete", "no_visual", "no_audio"):
        result = speaker.review_speaker_prediction(condition, before, fixed, None, profile)
        assert result["label"] == fixed["label"]
        assert result["scores"] == fixed["scores"]
