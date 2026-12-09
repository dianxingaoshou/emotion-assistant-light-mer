from emotion_assistant.light_mer_gain_gate import apply_head, should_request, use_reviewer
from emotion_assistant.light_mer_head import HEAD_VERSION, LABELS
from scripts.light_mer_omni_worker import balanced_question


def test_frozen_head_uses_the_availability_bit_without_inventing_a_feature():
    profile = {
        "version": HEAD_VERSION,
        "labels": LABELS,
        "blocks": ["audio", "text"],
        "statistics": {"audio": {"mean": [0.], "scale": [1.]}, "text": {"mean": [0.], "scale": [1.]}},
        "coefficients": [[0., 0., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]],
        "intercepts": [0., 0., 0.],
    }
    initial = {"status": "ok", "label": "negative", "head_features": {"audio": [0.]}}
    assert apply_head(initial, profile)["label"] == "neutral"
    assert initial["label"] == "negative"


def test_review_requires_positive_gain_in_the_active_condition():
    profile = {"thresholds": {"complete": .08, "no_text": 0.}}
    assert not should_request(.07, "complete", profile)
    assert should_request(.08, "complete", profile)
    assert not should_request(0., "no_text", profile)
    assert should_request(.01, "no_text", profile)
    assert not should_request(.30, "no_audio", profile)


def test_balanced_review_cannot_override_on_abstention_or_extra_evidence():
    primary = {"status": "ok", "label": "negative", "scores": {"negative": .6, "neutral": .3, "positive": .1},
               "used_modalities": ["audio"]}
    reply = {"status": "ok", "label": "positive", "scores": {"negative": .1, "neutral": .2, "positive": .6,
                                                            "abstain": .1}, "seen": ["audio"]}
    policy = {"override": {"require_same_evidence": True}}
    assert use_reviewer(primary, reply, policy)["label"] == "positive"
    assert use_reviewer(primary, {**reply, "seen": ["audio", "visual"]}, policy) == primary
    assert use_reviewer(primary, {**reply, "status": "abstain"}, policy) == primary
    question = balanced_question("full", {"audio"})
    assert "依据实际提供的声音语气" in question and "表情画面" not in question
    assert all(tag in question for tag in ("A 负向", "B 中性", "C 正向", "D 证据不足"))
