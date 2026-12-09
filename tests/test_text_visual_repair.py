import numpy as np
import pytest

from emotion_assistant.text_visual_repair import EVIDENCE_DIM, RESIDUAL_DIM, VERSION, TextVisualRepair


def fixture_model(visual_bias=(0, 2, 0)):
    heads = {}
    for name, size in EVIDENCE_DIM.items():
        heads[name] = {"mean": np.zeros(size), "scale": np.ones(size), "weight": np.zeros((3, size)),
                       "bias": (0, 2, 0) if name == "text" else visual_bias}
    weights = {arm: np.zeros((size, 3)) for arm, size in RESIDUAL_DIM.items()}
    for values in weights.values():
        values[1, 1] = 1
    return TextVisualRepair({"version": VERSION, "heads": heads, "residual": weights})


def baseline(label):
    scores = {"negative": .1, "neutral": .36, "positive": .1}
    scores[label] += .44
    return {"label": label, "scores": scores, "status": "ok", "used_modalities": ["text", "visual"]}


EVIDENCE = {"text": [0.0] * EVIDENCE_DIM["text"], "visual": [0.0] * EVIDENCE_DIM["visual"], "visual_quality": .7}


@pytest.mark.parametrize("condition", ["complete", "no_visual", "no_text"])
def test_review_leaves_other_conditions_unchanged(condition):
    old = baseline("negative")
    result = fixture_model().predict(condition, old, {}, "text_visual")
    assert result["label"] == old["label"] and result["scores"] == old["scores"]


def test_review_protects_old_neutral_and_can_recover_missed_neutral():
    assert fixture_model().predict("no_audio", baseline("neutral"), EVIDENCE, "text_visual")["reason"] == "protected_neutral"
    assert fixture_model().predict("no_audio", baseline("negative"), EVIDENCE, "text_visual")["label"] == "neutral"


def test_positive_to_neutral_requires_credible_corroboration():
    old = baseline("positive")
    no_face = {**EVIDENCE, "visual": None, "visual_quality": 0.0}
    assert fixture_model().predict("no_audio", old, no_face, "text_only")["label"] == "neutral"
    assert fixture_model().predict("no_audio", old, no_face, "text_visual")["reason"] == "positive_requires_visual_corroboration"
    assert fixture_model((2, 0, 0)).predict("no_audio", old, EVIDENCE, "text_visual")["label"] == "positive"
    assert fixture_model().predict("no_audio", old, EVIDENCE, "text_visual")["label"] == "neutral"


def test_missing_text_keeps_old_prediction():
    result = fixture_model().predict("no_audio", baseline("negative"), {**EVIDENCE, "text": None}, "text_visual")
    assert result["reason"] == "missing_transcript_evidence"
