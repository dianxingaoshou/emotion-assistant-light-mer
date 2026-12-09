"""Audit each frozen MER2023 prediction stage under text withholding."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts.evaluate_mer2023_light_mer_only import check_light, read_light_receipt
from scripts.evaluate_mer2023_negative_guard import (
    EXPECTED_CLIPS,
    EXPECTED_SUPPORT,
    OUTPUT_LABELS,
    metrics,
    read_baseline_receipt,
    read_raw_baseline,
    read_roster,
    scores,
)
from scripts.evaluate_modal_contribution import digest, identity, rows, write_atomic


STAGES = ("light", "legacy", "unguarded", "guarded")
PAIRS = (("light", "legacy"), ("legacy", "unguarded"), ("head", "unguarded"),
         ("unguarded", "guarded"), ("light", "guarded"))


def stage_summary(observations, stage):
    counts = np.zeros((len(LABELS), len(OUTPUT_LABELS)), dtype=int)
    for row in observations:
        predicted = row[stage]["label"] or "no_prediction"
        counts[LABELS.index(row["truth"]), OUTPUT_LABELS.index(predicted)] += 1
    return {
        **scores(metrics(counts)),
        "correct": int(np.trace(counts[:, :len(LABELS)])),
        "confusion": {truth: dict(zip(OUTPUT_LABELS, vector.tolist(), strict=True))
                      for truth, vector in zip(LABELS, counts, strict=True)},
    }


def transitions(observations, first, second):
    changed = Counter((row["truth"], row[first]["label"], row[second]["label"])
                      for row in observations if row[first]["label"] != row[second]["label"])
    by_truth = {}
    for label in LABELS:
        entries = {(before, after): n for (truth, before, after), n in changed.items() if truth == label}
        by_truth[label] = {
            "changed": sum(entries.values()),
            "corrected": sum(n for (_, after), n in entries.items() if after == label),
            "broken": sum(n for (before, _), n in entries.items() if before == label),
            "wrong_to_wrong": sum(n for (before, after), n in entries.items() if label not in (before, after)),
            "corrected_to_neutral": sum(n for (_, after), n in entries.items() if label == after == "neutral"),
            "correct_moved_to_neutral": entries.get((label, "neutral"), 0),
        }
    direction = Counter()
    for (_, before, after), count in changed.items():
        direction[(before or "no_prediction", after or "no_prediction")] += count
    return {
        "changed": sum(changed.values()),
        "direction": [{"from": before, "to": after, "n": count}
                      for (before, after), count in sorted(direction.items())],
        "by_truth": by_truth,
    }


def run(args):
    manifest, _ = read_roster(args.roster, set())
    baseline_receipt = args.baseline.parent / "identity.json"
    run_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    if profile["input"] != "head" or profile["condition_weights"].get("no_text", profile["pooled_weight"]) != .5:
        raise ValueError("Expected the frozen 50:50 head/teacher configuration")
    baseline = read_raw_baseline(args.baseline, manifest, run_id, profile)

    light_receipt = args.light_predictions.parent / "identity.json"
    light_id, _ = read_light_receipt(light_receipt, args.roster, args.baseline)
    expected = {key for key in manifest if key[-1] == "no_text"}
    observations = {}
    for item in rows(args.light_predictions):
        if item["condition"] != "no_text":
            continue
        key = (*identity(item), item["condition"])
        if key not in expected or key in observations:
            raise ValueError(f"Unexpected or duplicate fresh standalone prediction: {key}")
        prior = baseline[key]
        checked = check_light(item, manifest[key], prior, light_id)
        if (checked["max_score_absolute_difference"] != 0.0
                or not all(checked[name] for name in ("transcript", "status", "label", "modalities", "scores"))):
            raise ValueError(f"Fresh Stage 2 disagrees with the archived no-text prediction: {key}")
        observations[key] = {**prior, "light": item["light"]}
    if observations.keys() != expected or len(observations) != EXPECTED_CLIPS:
        raise ValueError("The ablation must include all 411 originals exactly once")
    items = list(observations.values())
    if any(row["unguarded"]["legacy_weight"] != .5 for row in items):
        raise ValueError("A no-text prediction fell back from 50:50 fusion")

    report = {
        "dataset": "mer2023",
        "condition": "no_text",
        "originals": EXPECTED_CLIPS,
        "class_support": EXPECTED_SUPPORT,
        "frozen_label_rule": "negative if valence < 0, neutral if = 0, positive if > 0",
        "fusion": {"inputs": ["project_classification_head", "legacy_teacher"], "legacy_weight": .5,
                   "neutral_guard_strength": .5},
        "exact_fresh_standalone_no_text_parity": EXPECTED_CLIPS,
        "stages": {stage: stage_summary(items, stage) for stage in STAGES},
        "component_head_reference": stage_summary(items, "head"),
        "transitions": {f"{first}_to_{second}": transitions(items, first, second) for first, second in PAIRS},
        "fixed_guard_relabelled_ids": [row["id"] for row in items
                                      if row["unguarded"]["label"] != row["guarded"]["label"]],
        "input_sha256": {str(path.resolve()): digest(path) for path in (
            args.roster, args.baseline, baseline_receipt, args.light_predictions, light_receipt,
        )},
    }
    write_atomic(args.report, report)
    print(f"Audited four stages on {len(items)} exact no-text originals.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--light-predictions", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new ablation report path")
    run(args)


if __name__ == "__main__":
    main()
