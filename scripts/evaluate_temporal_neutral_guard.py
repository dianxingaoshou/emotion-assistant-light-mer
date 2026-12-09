"""Evaluate static and temporal neutral protection on all MER2023 Test1 originals."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from emotion_assistant import temporal_neutral_guard
from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts.benchmark_wemm_light_mer import json_hash
from scripts import capture_temporal_neutral_guard_evidence as capture_module
from scripts.evaluate_mer2023_negative_guard import (
    EMPTY_TEXT_SHA256,
    EXPECTED_CLIPS,
    EXPECTED_SUPPORT,
    OUTPUT_LABELS,
    REPORT_MEASURES,
    metrics,
    read_baseline_receipt,
    read_raw_baseline,
    read_roster,
    scores,
)
from scripts.evaluate_modal_contribution import CONDITIONS, MEDIA_ID, SEED, digest, identity, rows, write_atomic
from scripts.evaluate_no_text_neutral_review import is_hash


NO_TEXT = "no_text"
ARMS = ("old_guarded", "static_guard", "temporal_guard")
PAIRS = ((0, 1), (0, 2), (1, 2))
CHANGE_COUNTS = ("changed", "corrected", "broken", "wrong_to_wrong")
MODALITIES = temporal_neutral_guard.MODALITIES


def read_policy(path):
    bundle = json.loads(path.read_bytes())
    if (bundle["version"] != temporal_neutral_guard.VERSION
            or bundle["code_sha256"] != digest(Path(temporal_neutral_guard.__file__))
            or bundle["fit_code_sha256"] != digest(Path(__file__).with_name("fit_temporal_neutral_guard.py"))
            or set(bundle["policies"]) != {"static", "temporal"}):
        raise ValueError("Temporal policy bundle differs from the locked review code or arm definitions")
    for name, policy in bundle["policies"].items():
        temporal_neutral_guard.validate_policy(policy)
        if policy["mode"] != name:
            raise ValueError(f"Wrong mode for the {name} policy")

    hashes, groups = bundle["calibration_sha256"], bundle["calibration_sources"]
    if not isinstance(hashes, list) or not hashes or not all(is_hash(value) for value in hashes):
        raise ValueError("Expected calibration original media hashes")
    if (not isinstance(groups, list) or not groups
            or not all(isinstance(pair, list) and len(pair) == 2 and all(isinstance(s, str) and s for s in pair)
                       for pair in groups)
            or any(dataset == "mer2023" for dataset, _ in groups)):
        raise ValueError("Calibration must attest non-MER2023 dataset and source pairs")
    pinned = bundle["calibration_inputs_sha256"]
    if not isinstance(pinned, dict) or not pinned:
        raise ValueError("The policy bundle is missing pinned calibration inputs")
    hashes, groups = set(hashes), {tuple(pair) for pair in groups}
    indexes = []
    for file, expected in pinned.items():
        path = Path(file)
        if not Path(file).is_absolute() or not is_hash(expected) or digest(path) != expected:
            raise ValueError(f"Calibration input changed after lock: {path}")
        if path.suffix != ".jsonl":
            continue
        index = {}
        input_hashes, input_groups = set(), set()
        for row in rows(path):
            key = identity(row)
            if key in index or row["condition"] != NO_TEXT:
                raise ValueError(f"Duplicate or non-no-text calibration original: {path}, {key}")
            index[key] = tuple(row[field] for field in MEDIA_ID)
            input_hashes.add(row["sha256"])
            input_groups.add((row["dataset"], row["source"]))
        if input_hashes != hashes or len(input_hashes) != len(index) or input_groups != groups:
            raise ValueError(f"Calibration sources or media differ from the locked policy: {path}")
        indexes.append(index)
    if len(indexes) != 2 or indexes[0] != indexes[1]:
        raise ValueError("Calibration baseline and temporal evidence must cover the same originals")
    return bundle, hashes, groups


def read_probe_receipt(path, roster, baseline, expected):
    receipt = json.loads(path.read_bytes())
    protocol = receipt["protocol"]
    pinned = protocol["files"]
    required = (roster, baseline, Path(capture_module.__file__), Path(temporal_neutral_guard.__file__))
    files = {str(item.resolve()): digest(item) for item in required}
    models = {name: capture_module.VERSIONS[name] for name in ("audio", "face", "visual")}
    if (receipt["id"] != json_hash(protocol) or protocol["version"] != capture_module.VERSION
            or protocol["window_count"] != capture_module.WINDOW_COUNT or protocol["originals"] != EXPECTED_CLIPS
            or protocol["eligible_originals"] != expected or protocol["transcript"] != "empty / no recognition"
            or protocol["models"] != models or protocol["device"] not in {"cpu", "cuda"}
            or any(pinned.get(file) != value for file, value in files.items())):
        raise ValueError("Temporal probe receipt does not match the frozen no-text capture protocol")
    for file, expected in pinned.items():
        if not Path(file).is_absolute() or not is_hash(expected) or digest(Path(file)) != expected:
            raise ValueError(f"Temporal input changed since capture: {file}")
    return receipt


def bounded(value, maximum=1):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= maximum


def check_windows(row, key):
    duration, track, windows = row["duration_s"], row["face_track_min_iou"], row["windows"]
    count = capture_module.WINDOW_COUNT
    if (not bounded(duration, float("inf")) or not duration or track is not None and not bounded(track)
            or not isinstance(windows, list) or len(windows) != count):
        raise ValueError(f"Invalid original duration, face track, or window count: {key}")
    expected_fields = {"start_s", "end_s", *(name + suffix for name in MODALITIES
                       for suffix in ("", "_quality", "_info"))}
    for index, window in enumerate(windows):
        if (not isinstance(window, dict) or set(window) != expected_fields or not bounded(window["start_s"], duration)
                or not bounded(window["end_s"], duration + 1e-8)
                or not isclose(window["start_s"], index * duration / count, abs_tol=1e-8)
                or not isclose(window["end_s"], (index + 1) * duration / count, abs_tol=1e-8)):
            raise ValueError(f"Invalid aligned time windows: {key}")
        for name in MODALITIES:
            estimates, quality, info = window[name], window[f"{name}_quality"], window[f"{name}_info"]
            status = info.get("status") if isinstance(info, dict) else None
            if not isinstance(status, str) or not status or not bounded(quality):
                raise ValueError(f"Invalid {name} quality: {key}, window {index}")
            if estimates is None:
                if status == "available" or quality != 0:
                    raise ValueError(f"Unavailable {name} must have zero quality: {key}, window {index}")
            elif (status != "available" or not isinstance(estimates, dict) or set(estimates) != set(LABELS)
                  or not all(bounded(value) for value in estimates.values())
                  or not isclose(fsum(estimates.values()), 1., abs_tol=1e-6)):
                raise ValueError(f"Invalid {name} probability vector: {key}, window {index}")


def read_probes(path, originals, eligible, run_id):
    probes = {}
    for row in rows(path):
        key = identity(row)
        if (key not in eligible or key in probes or any(row[field] != originals[key][field] for field in MEDIA_ID)
                or row["condition"] != NO_TEXT or row["run_id"] != run_id
                or row["transcript_sha256"] != EMPTY_TEXT_SHA256):
            raise ValueError(f"Unexpected, duplicate, or text-bearing temporal probe: {key}")
        check_windows(row, key)
        probes[key] = row
    if probes.keys() != eligible:
        raise ValueError(f"Fresh temporal capture must contain every eligible original: {len(probes)}/{len(eligible)}")
    return probes


def evidence_support(probes):
    categories = {name: Counter() for name in (*MODALITIES, "aligned")}
    statuses = {name: Counter() for name in MODALITIES}
    for row in probes.values():
        available = {}
        for name in MODALITIES:
            available[name] = [window[name] is not None and window[f"{name}_quality"] > 0 for window in row["windows"]]
            statuses[name].update(window[f"{name}_info"]["status"] for window in row["windows"])
        available["aligned"] = [a and v for a, v in zip(available["audio"], available["visual"], strict=True)]
        for name, mask in available.items():
            categories[name]["usable_windows"] += sum(mask)
            categories[name]["clips_with_usable_windows"] += any(mask)
            categories[name]["clips_with_adjacent_usable_windows"] += any(a and b for a, b in zip(mask, mask[1:]))
    return {"by_modality": {name: dict(counts) for name, counts in categories.items()},
            "window_statuses": {name: dict(counts) for name, counts in statuses.items()}}


def evaluate(baseline, originals, probes, policies):
    grouped = {condition: [] for condition in CONDITIONS}
    for key, frozen in baseline.items():
        condition = key[-1]
        unguarded, guarded = frozen["unguarded"], frozen["guarded"]
        evidence = probes.get(key[:3]) if condition == NO_TEXT else None
        row = {
            **{field: frozen[field] for field in MEDIA_ID},
            "condition": condition,
            "valence": originals[key[:3]]["valence"],
            "unguarded": unguarded,
            "old_guarded": guarded,
            "fresh_temporal_evidence": evidence is not None,
        }
        for name, policy in policies.items():
            changed = temporal_neutral_guard.review_prediction(condition, unguarded, guarded, evidence, policy)
            picked = (changed["label"], changed["scores"])
            if picked != (guarded["label"], guarded["scores"]) and (evidence is None
                    or not temporal_neutral_guard.is_eligible(unguarded, guarded)
                    or picked != (unguarded["label"], unguarded["scores"])):
                raise ValueError(f"{name} review bypassed the locked neutral protection outside an eligible row: {key}")
            row[f"{name}_guard"] = changed
        grouped[condition].append(row)
    return grouped


def summaries(items, draws):
    if len(items) != EXPECTED_CLIPS or len({identity(row) for row in items}) != EXPECTED_CLIPS:
        raise ValueError("Each condition must contain all 411 matched originals")
    counts = np.zeros((EXPECTED_CLIPS, len(ARMS), len(LABELS), len(OUTPUT_LABELS)), dtype=np.int64)
    per_truth = {pair: {label: Counter() for label in LABELS} for pair in PAIRS}
    retained = {name: Counter() for name in ARMS}
    reasons = {name: Counter() for name in ARMS[1:]}
    n_rescued = 0
    for index, item in enumerate(items):
        true = item["truth"]
        chosen = [item[name]["label"] for name in ARMS]
        before = item["unguarded"]["label"]
        n_rescued += true == chosen[0] == "neutral" and before in {"negative", "positive"}
        for j, name in enumerate(ARMS):
            label = chosen[j]
            counts[index, j, LABELS.index(true), OUTPUT_LABELS.index(label or "no_prediction")] += 1
            if j:
                reasons[name][item[name]["reason"]] += 1
            if true == chosen[0] == "neutral" and before in {"negative", "positive"}:
                retained[name]["old_neutral_rescues_retained" if label == true else "old_neutral_rescues_lost"] += 1
            if true == before and true in {"negative", "positive"} and chosen[0] == "neutral":
                retained[name][f"recovered_{true}_made_neutral_by_old_guard"] += label == true
        for first, second in PAIRS:
            old, new = chosen[first], chosen[second]
            if old != new:
                trace = per_truth[first, second][true]
                trace["changed"] += 1
                trace["corrected"] += new == true
                trace["broken"] += old == true
                trace["wrong_to_wrong"] += true not in (old, new)

    observed = counts.sum(axis=0)
    estimates = metrics(observed)
    bootstrap = np.random.default_rng(SEED).multinomial(
        EXPECTED_CLIPS, np.full(EXPECTED_CLIPS, 1 / EXPECTED_CLIPS), size=draws,
    )
    samples = metrics((bootstrap @ counts.reshape(EXPECTED_CLIPS, -1)).reshape(draws, *observed.shape))
    pairs = {}
    for first, second in PAIRS:
        delta = samples[:, second] - samples[:, first]
        intervals = {}
        for measure, column in zip(REPORT_MEASURES, delta.T, strict=True):
            finite = column[np.isfinite(column)]
            intervals[measure] = np.quantile(finite, [.025, .975]).tolist() if len(finite) else None
        pairs[f"{ARMS[second]}_vs_{ARMS[first]}"] = {
            "delta": scores(estimates[second] - estimates[first]),
            "ci95": intervals,
            "transitions": {label: {key: per_truth[first, second][label][key] for key in CHANGE_COUNTS}
                            for label in LABELS},
        }
    arms = {}
    retention_fields = ("old_neutral_rescues_retained", "old_neutral_rescues_lost",
                        "recovered_negative_made_neutral_by_old_guard", "recovered_positive_made_neutral_by_old_guard")
    for i, name in enumerate(ARMS):
        arms[name] = {
            **scores(estimates[i]),
            "confusion": {label: dict(zip(OUTPUT_LABELS, vector.tolist(), strict=True))
                          for label, vector in zip(LABELS, observed[i], strict=True)},
            "neutral_guard_tradeoff": {key: retained[name][key] for key in retention_fields},
        }
    return {
        "n": len(items),
        "arms": arms,
        "paired": pairs,
        "old_neutral_rescues": n_rescued,
        "clips_with_fresh_temporal_evidence": sum(row["fresh_temporal_evidence"] for row in items),
        "review_reasons": {name: dict(counts) for name, counts in reasons.items()},
    }


def run(args):
    bundle, development_hashes, development_sources = read_policy(args.policy)
    manifest, originals = read_roster(args.roster, development_hashes)
    if development_sources & {(row["dataset"], row["source"]) for row in originals.values()}:
        raise ValueError("Evaluation sources overlap with policy calibration sources")
    baseline_receipt = args.baseline.parent / "identity.json"
    baseline_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    baseline = read_raw_baseline(args.baseline, manifest, baseline_id, profile)
    eligible = {key[:3] for key, row in baseline.items() if key[-1] == NO_TEXT
                and temporal_neutral_guard.is_eligible(row["unguarded"], row["guarded"])}
    probe_receipt = args.temporal_predictions.parent / "identity.json"
    capture = read_probe_receipt(probe_receipt, args.roster, args.baseline, len(eligible))
    probes = read_probes(args.temporal_predictions, originals, eligible, capture["id"])
    grouped = evaluate(baseline, originals, probes, bundle["policies"])
    files = (args.roster, args.baseline, baseline_receipt, args.temporal_predictions, probe_receipt,
             args.policy, Path(__file__))
    report = {
        "dataset": "mer2023",
        "official_split": "Test1 (MER-MULTI)",
        "originals": len(originals),
        "n": len(baseline),
        "class_support": EXPECTED_SUPPORT,
        "label_rule": "valence < 0 negative; valence = 0 neutral; valence > 0 positive",
        "bootstrap_draws": args.bootstrap,
        "bootstrap_unit": "paired original clip; shared movie sources are unverified",
        "bootstrap_seed": SEED,
        "calibration_originals": len(development_hashes),
        "calibration_sources": len(development_sources),
        "policy_sha256": digest(args.policy),
        "review_code_sha256": bundle["code_sha256"],
        "fresh_temporal_probe_id": capture["id"],
        "fresh_temporal_probes": {
            "count": len(probes),
            "condition": NO_TEXT,
            "models": capture["protocol"]["models"],
            "windows_per_original": capture_module.WINDOW_COUNT,
            **evidence_support(probes),
        },
        "inputs_sha256": {str(path.resolve()): digest(path) for path in files},
        "groups": {condition: summaries(items, args.bootstrap) for condition, items in grouped.items()},
    }
    write_atomic(args.predictions, (row for items in grouped.values() for row in items), lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(baseline)} original-condition pairs, {len(probes)} with fresh temporal evidence.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "baseline", "temporal-predictions", "policy", "predictions", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if (args.bootstrap < 1 or args.predictions.resolve() == args.report.resolve()
            or any(path.exists() for path in (args.predictions, args.report))):
        parser.error("Choose two separate new outputs and a positive bootstrap size")
    run(args)


if __name__ == "__main__":
    main()
