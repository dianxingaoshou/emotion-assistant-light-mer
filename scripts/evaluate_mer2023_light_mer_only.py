"""Compare a fresh standalone Stage 2 run with the frozen MER2023 controls."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

import numpy as np

from emotion_assistant import negative_stance_guard
from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts.benchmark_wemm_light_mer import json_hash
from scripts.capture_light_mer_modal_contribution import original_reference, text_hash
from scripts.evaluate_mer2023_negative_guard import (
    EMPTY_TEXT_SHA256, EXPECTED_CLIPS, EXPECTED_SUPPORT, NEGATIVE_GUARD_SHA256, OUTPUT_LABELS,
    POLICY_SHA256, REPORT_MEASURES, STAGE2_SHA256, metrics, read_baseline_receipt,
    read_raw_baseline, read_roster, read_semantics, scores,
)
from scripts.evaluate_modal_contribution import CONDITIONS, MEDIA_ID, SEED, digest, identity, rows, write_atomic
from scripts.evaluate_negative_stance_guard import evaluate, read_probe


ARMS = ("light_mer_only", "old_guarded", "negative_guard")
PAIRS = ((0, 1), (0, 2), (1, 2))
TRANSITIONS = ("changed", "corrected", "broken", "wrong_to_wrong")
FRESH_SCHEMA = "mer2023-light-mer-only-v1"
SCORE_ATOL = 1e-6
PARITY = ("transcript", "status", "label", "modalities", "scores")


def read_frozen_controls(args, manifest, originals):
    report = json.loads(args.prior_report.read_bytes())
    archived = args.baseline.resolve()
    baseline_receipt = archived.parent / "identity.json"
    files = {Path(path).resolve(): sha for path, sha in report["inputs_sha256"].items()}
    if (report["dataset"] != "mer2023" or report["n"] != len(manifest)
            or report["class_support"] != EXPECTED_SUPPORT
            or report["policy_sha256"] != POLICY_SHA256 or report["negative_guard_sha256"] != NEGATIVE_GUARD_SHA256
            or digest(Path(negative_stance_guard.__file__)) != NEGATIVE_GUARD_SHA256
            or set(CONDITIONS) != report["groups"].keys()
            or not {args.roster.resolve(), archived, baseline_receipt} <= files.keys()):
        raise ValueError("Previous report does not match the frozen MER2023 comparison")
    for path, sha in files.items():
        if digest(path) != sha:
            raise ValueError(f"Previous report input changed: {path}")
    run_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    baseline = read_raw_baseline(args.baseline, manifest, run_id, profile)
    semantic_path, cue_path, policy_path = (
        next(path for path in files if path.name == name)
        for name in ("semantics.jsonl", "negative-evidence.jsonl", "policy.json")
    )
    semantics = read_semantics(semantic_path, args.roster, manifest, originals)
    cues = read_probe(cue_path, semantics)
    if files[policy_path] != POLICY_SHA256:
        raise ValueError("Guard policy changed after the previous experiment")
    policy = json.loads(policy_path.read_bytes())
    replayed = {(*identity(item), item["condition"]): item
                for item in evaluate(baseline, semantics, cues, policy, {})}
    controls = {}
    for row in rows(args.prior_predictions):
        key = (*identity(row), row["condition"])
        if (key in controls or key not in replayed
                or row != {**replayed[key], "valence": manifest[key]["valence"]}):
            raise ValueError(f"Previous guard decision differs from the frozen evidence replay: {key}")
        controls[key] = row
    if controls.keys() != manifest.keys():
        raise ValueError("Previous predictions do not cover all 411 originals in four conditions")
    return controls, baseline, baseline_receipt, report


def read_light_receipt(path, roster, archived):
    receipt = json.loads(path.read_bytes())
    protocol = receipt["protocol"]
    files = protocol["files"]
    expected_route = {"artifact_schema": FRESH_SCHEMA, "route": "light_mer_only", "head_classifier": False,
                      "legacy_teacher": False, "qwen_review": False, "stage_sha256": STAGE2_SHA256}
    if (receipt["id"] != json_hash(protocol)
            or any(protocol.get(key) != value for key, value in expected_route.items())
            or Path(protocol["roster_path"]).resolve() != roster.resolve()
            or Path(protocol["old_baseline"]).resolve() != archived.resolve()
            or {key: frozenset(value) for key, value in protocol["masks"].items()} != CONDITIONS
            or not {str(roster.resolve()), str(archived.resolve())} <= files.keys()):
        raise ValueError("Fresh inference receipt is not the original standalone Stage 2 route")
    for file, sha in files.items():
        if digest(Path(file)) != sha:
            raise ValueError(f"Fresh original Light-MER input changed: {file}")
    return receipt["id"], protocol


def score_difference(first, second):
    if first is None or second is None:
        return 0.0 if first is second else None
    return max(abs(first[label] - second[label]) for label in LABELS)


def check_light(row, expected, archived, run_id):
    condition = expected["condition"]
    reference = text_hash(original_reference(expected))
    transcript = row.get("transcript_sha256")
    light = row["light"]
    if (any(row[field] != expected[field] for field in MEDIA_ID) or row.get("run_id") != run_id
            or row.get("reference_sha256") != reference or not isinstance(transcript, str)
            or len(transcript) != 64 or any(char not in "0123456789abcdef" for char in transcript)
            or (condition in {"no_audio", "no_text"} and transcript != reference)
            or not set(light.get("used_modalities", ())) <= CONDITIONS[condition]
            or (condition == "no_audio" and reference == EMPTY_TEXT_SHA256 and "text" in light["used_modalities"])
            or light["label"] not in (*LABELS, None)):
        raise ValueError(f"Fresh run violates the locked original, transcript or input mask: {identity(row)} / {condition}")
    fresh_scores = light["scores"]
    if fresh_scores is not None and (set(fresh_scores) != set(LABELS)
                                     or not all(isfinite(x) and 0 <= x <= 1 for x in fresh_scores.values())):
        raise ValueError(f"Invalid standalone score vector: {identity(row)} / {condition}")
    prior = archived["light"]
    gap = score_difference(fresh_scores, prior["scores"])
    return {"transcript": transcript == archived["transcript_sha256"], "status": light["status"] == prior["status"],
            "label": light["label"] == prior["label"], "modalities": set(light["used_modalities"]) == set(prior["used_modalities"]),
            "scores": gap is not None and gap <= SCORE_ATOL, "max_score_absolute_difference": gap}


def summarize(items, draws, prior_summary):
    if len(items) != EXPECTED_CLIPS:
        raise ValueError("Each condition must include 411 paired originals")
    counts = np.zeros((len(items), len(ARMS), len(LABELS), len(OUTPUT_LABELS)), dtype=np.int64)
    transitions, discrepancies = {pair: {name: Counter() for name in LABELS} for pair in PAIRS}, []
    parity = Counter()
    gaps, elapsed = [], []
    for i, row in enumerate(items):
        truth = row["truth"]
        outcomes = tuple(row[arm]["label"] for arm in ARMS)
        for j, outcome in enumerate(outcomes):
            counts[i, j, LABELS.index(truth), OUTPUT_LABELS.index(outcome) if outcome in LABELS else -1] += 1
        for pair in PAIRS:
            a, b = pair
            if outcomes[a] != outcomes[b]:
                changes = transitions[pair][truth]
                changes["changed"] += 1
                changes["corrected"] += outcomes[b] == truth
                changes["broken"] += outcomes[a] == truth
                changes["wrong_to_wrong"] += outcomes[a] != truth and outcomes[b] != truth
        compared = row["parity_vs_prior_light"]
        failed = [field for field in PARITY if not compared[field]]
        parity.update(failed)
        if failed:
            discrepancies.append({"id": row["id"], "fields": failed})
        gap = compared["max_score_absolute_difference"]
        if gap is not None:
            gaps.append(gap)
        seconds = row["light_mer_only_timing"].get("total_s")
        if type(seconds) in (float, int) and isfinite(seconds) and seconds >= 0:
            elapsed.append(seconds)
    observed = counts.sum(axis=0)
    values = metrics(observed)
    arms = {}
    for j, arm in enumerate(ARMS):
        confusion = {label: dict(zip(OUTPUT_LABELS, observed[j, i].tolist(), strict=True))
                     for i, label in enumerate(LABELS)}
        arm_metrics = scores(values[j])
        if arm in prior_summary["arms"]:
            prior = prior_summary["arms"][arm]
            if confusion != prior["confusion"] or any(abs(arm_metrics[k] - prior[k]) > 1e-12 for k in REPORT_MEASURES):
                raise ValueError(f"Previous report metrics do not match its locked per-clip records: {arm}")
        arms[arm] = {**arm_metrics, "confusion": confusion, "abstained": int(observed[j, :, -1].sum())}
    weights = np.random.default_rng(SEED).multinomial(len(items), np.full(len(items), 1 / len(items)), size=draws)
    boot = metrics((weights @ counts.reshape(len(items), -1)).reshape(draws, *observed.shape))
    paired = {}
    for a, b in PAIRS:
        changes = transitions[(a, b)]
        key = f"{ARMS[b]}_vs_{ARMS[a]}"
        delta = boot[:, b] - boot[:, a]
        intervals = {name: np.quantile(column[np.isfinite(column)], [.025, .975]).tolist()
                     if np.isfinite(column).any() else None for name, column in zip(REPORT_MEASURES, delta.T, strict=True)}
        paired[key] = {"delta": scores(values[b] - values[a]), "ci95": intervals,
                       "transitions": {label: {name: changes[label][name] for name in TRANSITIONS} for label in LABELS}}
    timing = {"n": len(elapsed)}
    if elapsed:
        timing.update(sum_s=float(np.sum(elapsed)), p50_s=float(np.quantile(elapsed, .5)),
                      p95_s=float(np.quantile(elapsed, .95)))
    return {"n": len(items), "arms": arms, "paired": paired,
            "parity_vs_prior_light": {"all_fields_equal": len(items) - len(discrepancies),
                                     "mismatches": {field: parity[field] for field in PARITY},
                                     "max_score_absolute_difference": max(gaps, default=None),
                                     "discrepancies": discrepancies},
            "light_mer_only_timing": timing}


def run(args):
    manifest, originals = read_roster(args.roster, set())
    controls, baseline, baseline_receipt, prior = read_frozen_controls(args, manifest, originals)
    fresh_receipt = args.light_predictions.parent / "identity.json"
    run_id, protocol = read_light_receipt(fresh_receipt, args.roster, args.baseline)
    results = {}
    groups = {name: [] for name in CONDITIONS}
    for row in rows(args.light_predictions):
        condition = row["condition"]
        key = (*identity(row), condition)
        if key in results or key not in manifest:
            raise ValueError(f"Unexpected or duplicate fresh prediction: {key}")
        compared = check_light(row, manifest[key], baseline[key], run_id)
        control = controls[key]
        result = {**{field: row[field] for field in MEDIA_ID}, "condition": condition, "valence": control["valence"],
                  "light_mer_only": row["light"], "old_guarded": control["old_guarded"],
                  "negative_guard": control["negative_guard"], "parity_vs_prior_light": compared,
                  "light_mer_only_timing": row.get("timing", {})}
        results[key] = result
        groups[condition].append(result)
    if results.keys() != manifest.keys():
        raise ValueError("Fresh Light-MER predictions do not cover the full 411 × 4 frozen roster")
    paths = (args.roster, args.baseline, baseline_receipt, args.prior_predictions, args.prior_report,
             args.light_predictions, fresh_receipt, Path(__file__))
    report = {"dataset": "mer2023", "official_split": prior["official_split"], "n": len(results),
              "originals": EXPECTED_CLIPS, "class_support": EXPECTED_SUPPORT, "label_rule": prior["label_rule"],
              "bootstrap_draws": args.bootstrap, "bootstrap_unit": prior["bootstrap_unit"],
              "fresh_stage2_sha256": STAGE2_SHA256, "fresh_run_id": run_id, "score_atol": SCORE_ATOL,
              "timing_protocol": "Only fresh Stage 2 condition times were measured for this comparison. "
                                 "Same-clip preparation is shared; mask times after a cached stage are marginal.",
              "native_share_preparation": protocol.get("native_share_preparation"),
              "inputs_sha256": {str(path.resolve()): digest(path) for path in paths},
              "groups": {name: summarize(items, args.bootstrap, prior["groups"][name]) for name, items in groups.items()}}
    write_atomic(args.predictions, results.values(), lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated three matched arms on {len(results)} original-condition pairs.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("roster", "baseline", "prior-predictions", "prior-report", "light-predictions", "predictions", "report"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    outputs = {args.predictions.resolve(), args.report.resolve()}
    if len(outputs) != 2 or any(path.exists() for path in outputs) or args.bootstrap < 1:
        parser.error("Choose two new output paths and a positive bootstrap size")
    run(args)


if __name__ == "__main__":
    main()
