import pytest

from emotion_assistant import negative_stance_guard as guard
from emotion_assistant import stance_review


POLICY = {"version": stance_review.VERSION, "neutral_log_odds_bonus": 1.0}
OLD = {"label": "negative", "scores": {"negative": .55, "neutral": .4, "positive": .05},
       "status": "ok", "used_modalities": ["text", "visual"]}
NEUTRAL = {"status": "ok", "stance": "neutral", "kind": "report", "stance_quote": "昨晚断电了"}
CLEARED = {"status": "ok", "verdict": "absent", "cue_type": "none", "quote": ""}


def test_valid_quote_vetoes_an_otherwise_neutral_revision():
    cue = guard.validate_evidence({"verdict": "present", "cue_type": "derogation", "quote": "草包"}, "他还是个草包")
    result = guard.review_prediction("no_audio", OLD, NEUTRAL, POLICY, cue)
    assert result["reason"] == "grounded_negative_stance"
    assert result["label"] == "negative" and result["scores"] == OLD["scores"]


def test_stance_clearance_reuses_exactly_the_same_neutral_rule():
    expected = stance_review.review_prediction("no_audio", OLD, NEUTRAL, POLICY)
    assert expected["label"] == "neutral"
    assert guard.review_prediction("no_audio", OLD, NEUTRAL, POLICY, CLEARED) == expected


@pytest.mark.parametrize("probe", [None, {"status": "invalid_response"},
                                   {"status": "ok", "verdict": "insufficient", "cue_type": "unclear", "quote": ""}])
def test_unresolved_review_keeps_original_result(probe):
    assert guard.review_prediction("no_audio", OLD, NEUTRAL, POLICY, probe)["scores"] == OLD["scores"]


def test_rejects_unattributed_or_fabricated_quotes():
    assert guard.validate_evidence({"verdict": "present", "cue_type": "criticism", "quote": "太过分"}, "他到家了") == {
        "status": "invalid_response",
    }


def test_probe_requires_source_and_target_to_support_a_veto():
    payload = {"quote": "饭桶", "target_quote": "饭桶", "holder": "speaker",
               "cue_type": "derogation", "verdict": "present"}
    assert guard._validate_attribution(payload, "那人就是个饭桶")["verdict"] == "present"
    assert guard._validate_attribution({**payload, "holder": "other"}, "他说那人是饭桶")["status"] == "invalid_response"
    assert guard._validate_attribution({**payload, "target_quote": "那伙人"}, "那人就是个饭桶")["status"] == "invalid_response"
    assert guard.validate_evidence({"verdict": "absent", "cue_type": "none", "quote": "到家了"}, "他到家了") == {
        "status": "invalid_response",
    }


@pytest.mark.parametrize("condition,label", [("complete", "negative"), ("no_audio", "positive"), ("no_audio", "neutral")])
def test_noneligible_baseline_labels_do_not_depend_on_probe(condition, label):
    old = {**OLD, "label": label}
    assert guard.review_prediction(condition, old, NEUTRAL, POLICY, None)["label"] == label
