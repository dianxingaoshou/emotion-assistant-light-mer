import json

import pytest

from emotion_assistant.light_mer_legacy_fusion import (
    CONDITIONS, LABELS, combine, fit_profiles, guard_neutral_revision, protect_neutral,
)


def _result(label, *, confident=True):
    peak = 0.9 if confident else 0.6
    return {"label": label, "scores": {name: peak if name == label else (1 - peak) / 2 for name in LABELS}}


def test_neutral_protection_preserves_polarity_ratio_and_requires_a_neutral_vote():
    blended = {"label": "positive", "scores": {"negative": .1, "neutral": .3, "positive": .6}}
    negative = _result("negative")
    assert protect_neutral(blended, negative, negative, 1) == blended
    restored = protect_neutral(blended, _result("neutral"), negative, .5)
    assert restored["label"] == "neutral"
    assert restored["scores"]["positive"] / restored["scores"]["negative"] == pytest.approx(6)
    assert sum(restored["scores"].values()) == pytest.approx(1)


def test_neutral_revision_requires_more_support_when_fusion_has_a_large_polar_margin():
    blended = {"label": "positive", "scores": {"negative": .05, "neutral": .15, "positive": .8}}
    neutral, positive = _result("neutral"), _result("positive")
    profile = {"shared": {"single_strength": .625, "agreement_strength": .625, "single_max_gap": .5}}
    assert guard_neutral_revision(blended, neutral, positive, "complete", profile) == blended
    retained = guard_neutral_revision(blended, neutral, neutral, "complete", profile)
    assert retained["label"] == "neutral"
    assert sum(retained["scores"].values()) == pytest.approx(1.)


def _development():
    for dataset in ("chsims", "cmma"):
        for index in range(6):
            truth = LABELS[index % len(LABELS)]
            mistake = LABELS[(index + 1) % len(LABELS)]
            for condition in CONDITIONS:
                yield {
                    "dataset": dataset,
                    "source": f"video_{index}",
                    "condition": condition,
                    "split": "valid",
                    "truth": truth,
                    "light": _result(truth if condition == "no_text" else mistake),
                    "head": _result(truth),
                    "legacy": _result(mistake if condition == "no_text" else truth),
                }


def test_combine_normalizes_real_emotion_options_and_reports_added_evidence():
    light = {"label": "negative", "scores": {"negative": .6, "neutral": .35, "positive": .05},
             "used_modalities": ["text"], "status": "ok"}
    legacy = {"label": "neutral", "scores": {"negative": .03, "neutral": .5, "positive": .04, "abstain": .43},
              "seen": ["transcript", "video"], "status": "ok"}

    result = combine(light, legacy, "no_audio", {"pooled_weight": .5})

    assert result["label"] == "neutral"
    assert sum(result["scores"].values()) == pytest.approx(1)
    assert result["scores"]["neutral"] == pytest.approx((.35 + .5 / .57) / 2)
    assert result["used_modalities"] == ["text", "visual"]
    assert result["status"] == "ok"
    assert result["legacy_weight"] == .5
    assert result["legacy_changed_label"] is True
    assert light["label"] == "negative"


@pytest.mark.parametrize("invalid", [
    {"label": None, "status": "abstain"},
    {**_result("neutral"), "status": "timeout"},
    {**_result("neutral"), "scores": {"negative": 0, "neutral": float("nan"), "positive": 0}},
    {**_result("neutral"), "seen": ["video", "text"]},
])
def test_combine_keeps_light_if_legacy_unusable(invalid):
    light = _result("positive")
    result = combine(light, invalid, "no_visual", {"pooled_weight": .5})

    assert result["label"] == light["label"]
    assert result["scores"] == light["scores"]
    assert result["fusion_status"] == "legacy_unavailable"
    assert result["legacy_weight"] == 0


def test_equal_probabilities_still_prefer_light_and_no_legacy_replacement():
    light = {"label": "positive", "scores": {"positive": .75, "negative": .25, "neutral": 0}}
    legacy = {"label": "negative", "scores": {"positive": .25, "negative": .75, "neutral": 0}}

    assert combine(light, legacy, "complete", {"pooled_weight": .5})["label"] == "positive"
    assert combine(None, legacy, "complete", {"pooled_weight": .5})["label"] is None
    assert combine(light, legacy, "complete", {})["scores"] == light["scores"]


def test_fit_shrinks_mask_adjustments_and_tunes_each_light_input_independently():
    profiles = fit_profiles(_development())
    masked = profiles["original_masked"]

    assert profiles["original_fixed"]["pooled_weight"] == .5
    assert profiles["head_fixed"]["input"] == "head"
    assert profiles["head_pooled"]["pooled_weight"] == 0
    assert masked["pooled_weight"] == .5
    assert masked["condition_weights"]["complete"] == .5
    assert 0 < masked["condition_weights"]["no_text"] < .5
    assert masked["diagnostics"]["conditions"]["no_text"]["grid_weight"] == 0
    assert json.loads(json.dumps(profiles, allow_nan=False)) == profiles


def test_repeated_clips_from_one_source_do_not_outvote_other_sources():
    rows = list(_development())
    repeated = [row for row in rows if row["dataset"] == "cmma" and row["source"] == "video_0"]
    previous = fit_profiles(rows)["original_masked"]
    enlarged = fit_profiles([*rows, *repeated * 100])["original_masked"]

    assert previous["pooled_weight"] == enlarged["pooled_weight"]
    assert previous["condition_weights"] == enlarged["condition_weights"]


def test_sparse_mask_keeps_pooled_anchor_and_rejects_explicit_test_rows():
    rows = [row for row in _development() if not (row["condition"] == "no_text" and row["dataset"] == "cmma")]
    profile = fit_profiles(rows)["original_masked"]

    assert profile["condition_weights"]["no_text"] == profile["pooled_weight"]
    assert profile["diagnostics"]["conditions"]["no_text"]["decision"] == "insufficient_development_support"
    with pytest.raises(ValueError, match="development"):
        fit_profiles([{**rows[0], "split": "test"}])
