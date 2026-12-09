from copy import deepcopy

from emotion_assistant import dual_expert_guard as guard
from scripts.fit_dual_expert_guard import expert_examples
from test_speaker_temporal_guard import example


def classifier(size, winner, labels):
    return {"weights": [[0.] * size for _ in labels],
            "intercept": [3. if label == winner else 0. for label in labels]}


def policy(audio_label, visual_label):
    experts = {name: {**classifier(len(guard.MODAL_FEATURES), label, guard.LABELS),
                      "feature_names": guard.MODAL_FEATURES}
               for name, label in (("audio", audio_label), ("visual", visual_label))}
    return {"version": guard.VERSION, "labels": guard.LABELS, "outcomes": guard.OUTCOMES, "experts": experts,
            "router": {**classifier(len(guard.EVIDENCE_FEATURES), "restore_polar", guard.OUTCOMES),
                       "family": "experts_only", "feature_names": guard.EVIDENCE_FEATURES,
                       "preserve_unanimous_neutral": True, "min_expected_gain": .3}}


def test_training_uses_the_individual_annotation_in_each_head():
    _, _, evidence, _ = example()
    row = {**evidence, "truth_audio": "neutral", "truth_visual": "positive",
           "truth": "negative", "source": "independent-source"}
    assert expert_examples([row], "audio")[0][1] == "neutral"
    assert expert_examples([row], "visual")[0][1] == "positive"


def test_only_confirmed_face_track_reaches_visual_expert():
    _, _, evidence, _ = example()
    other_face = deepcopy(evidence)
    other_face["speaker_sync"]["confirmed_track"] = 4
    assert guard.modal_vector(evidence, "visual") is not None
    assert guard.modal_vector(other_face, "visual") is None
    assert guard.modal_vector(other_face, "audio") == guard.modal_vector(evidence, "audio")


def test_unanimous_neutral_can_preserve_fixed_decision():
    before, old, evidence, _ = example()
    profile = policy("neutral", "neutral")
    guard.validate_policy(profile)
    result = guard.review_dual_expert_prediction("no_text", before, old, evidence, profile)
    assert (result["label"], result["reason"]) == ("neutral", "both_experts_neutral")


def test_disagreement_can_restore_exact_existing_polar_decision():
    before, old, evidence, _ = example()
    result = guard.review_dual_expert_prediction("no_text", before, old, evidence, policy("neutral", "negative"))
    assert (result["label"], result["scores"]) == (before["label"], before["scores"])
    for mask in ("complete", "no_visual", "no_audio"):
        result = guard.review_dual_expert_prediction(mask, before, old, None, policy("neutral", "negative"))
        assert (result["label"], result["scores"]) == (old["label"], old["scores"])
