"""Optional text-and-visual countercheck for frozen whole-clip fusion."""

import math

from .light_mer_legacy_fusion import LABELS, combine, protect_neutral


GUARD_STRENGTH = .5
POLICIES = ("original", "branch_half", "branch_full", "qwen_half", "qwen_full")


def no_audio_question(_view, evidence):
    if evidence != {"text", "video"}:
        raise ValueError("This prompt requires the speaker's text and silent video")
    return ("只依据已给出的台词和静音画面，判断主要说话人这一句表达的情感倾向。"
            "先区分说话人的态度和台词中事件、其他人的态度。关注说话人本人的表情和动作。"
            "A 负向：有明确的负向评价或可观察的负向表达。"
            "B 中性：有事实陈述、报告或客观说明的证据，整体没有明确的极性表达。"
            "C 正向：有明确的正向评价或可观察的正向表达。"
            "D 证据不足：说话人难以识别、线索很弱或台词和表情明显冲突。"
            "只输出一个选项字母。")


def _distribution(values, labels=LABELS):
    if not isinstance(values, dict) or any(label not in values for label in labels):
        return None
    scores = {label: values[label] for label in labels}
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1 for x in scores.values()):
        return None
    total = math.fsum(scores.values())
    return {label: value / total for label, value in scores.items()} if total else None


def _supports(scores, pole):
    return max(LABELS, key=scores.__getitem__) == pole and scores[pole] - scores["neutral"] >= .10


def apply_review(original, head, legacy, condition, fusion, policy="original"):
    """Keep the standard fusion and neutral guard around any evidence-checked teacher adjustment."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown Qwen review policy {policy!r}")
    seed = head if fusion["input"] == "head" else original

    def protected(teacher):
        return protect_neutral(combine(seed, teacher, condition, fusion), original, head, GUARD_STRENGTH)

    baseline = protected(legacy)
    if policy == "original" or condition != "no_audio":
        return baseline, "standard_fusion"
    pole = baseline["label"]
    if (head.get("label") != "neutral" or pole not in ("negative", "positive")
            or baseline.get("fusion_status") != "blended"
            or set(legacy.get("used_modalities", ())) != {"visual", "text"}):
        return baseline, "no_neutral_override"

    primary = _distribution(head.get("scores"))
    teacher = _distribution(legacy.get("scores"))
    views = legacy.get("review_views") or {}
    text, visual = (_distribution(views.get(view)) for view in ("text", "visual"))
    if any(scores is None for scores in (text, visual, primary, teacher)):
        return baseline, "missing_countercheck"
    if _supports(text, pole) and _supports(visual, pole):
        return baseline, "corroborated_polarity"

    if policy.startswith("qwen_"):
        reviewer = views.get("joint") or {}
        joint = _distribution(reviewer.get("scores"), (*LABELS, "abstain"))
        if (joint is None or reviewer.get("label") != "neutral" or set(reviewer.get("seen", ())) != {"text", "video"}
                or joint["neutral"] < .45 or joint["neutral"] <= max(joint[label] for label in (*LABELS, "abstain") if label != "neutral")):
            return baseline, "qwen_neutral_unconfirmed"
        reference = _distribution(joint)
    else:
        reference = primary

    amount = .5 if policy.endswith("_half") else 1.
    revised_scores = {label: (1 - amount) * teacher[label] + amount * reference[label] for label in LABELS}
    patched = {**legacy, "label": max(LABELS, key=revised_scores.__getitem__), "scores": revised_scores}
    revised = protected(patched)
    if revised["label"] not in (pole, "neutral"):
        return baseline, "different_polar_override_rejected"
    return revised, "neutral_confirmed" if revised["label"] == "neutral" else "polarity_retained"
