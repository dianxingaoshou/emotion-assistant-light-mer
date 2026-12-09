"""Compare the locked supervised audio and face experts on MER2023 Test1."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from emotion_assistant import av_conflict_guard, dual_expert_guard, temporal_neutral_guard
from scripts import evaluate_av_conflict_guard as conflict
from scripts import evaluate_speaker_temporal_guard as speaker
from scripts import evaluate_temporal_neutral_guard as temporal
from scripts.evaluate_mer2023_negative_guard import EXPECTED_CLIPS, EXPECTED_SUPPORT
from scripts.evaluate_modal_contribution import MEDIA_ID, SEED, digest, identity, rows, write_atomic
from scripts.fit_temporal_neutral_guard import observations


METHOD = "dual_expert"
FIT_CODE = Path(__file__).with_name("fit_dual_expert_guard.py")
PRIOR = "prior_temporal"
FIXED = "old_guarded"
NO_TEXT = temporal.NO_TEXT


def indexed(path):
    items = {}
    hashes = set()
    for row in rows(path):
        key = identity(row)
        sha256 = row["sha256"]
        if key in items or sha256 in hashes or not speaker.is_hash(sha256):
            raise ValueError(f"Duplicate or invalid original in {path}: {key}")
        items[key] = row
        hashes.add(sha256)
    if not items:
        raise ValueError(f"Missing originals: {path}")
    return items


def one_named(pinned, name):
    found = [Path(path) for path in pinned if Path(path).name == name]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one pinned {name}")
    return found[0]


def assert_set(name, bundle, hashes, sources):
    if hashes != set(bundle[f"{name}_sha256"]) or sources != set(map(tuple, bundle[f"{name}_sources"])):
        raise ValueError(f"The fitted {name} provenance differs from the pinned data")


def read_expert_partition(pinned, split):
    data = indexed(one_named(pinned, f"chsims-{split}-features.jsonl"))
    roster_path = one_named(pinned, f"chsims-{split}-roster.jsonl")
    roster = indexed(roster_path)
    path = one_named(pinned, f"chsims-{split}-feature-receipt.json")
    receipt = json.loads(path.read_bytes())
    protocol = receipt["protocol"]
    if (receipt["id"] != speaker.json_hash(protocol) or protocol["split"] != split
            or protocol["version"] != "chsims-v2-dual-expert-capture-v1" or protocol["method"] != speaker.CAPTURE_METHOD
            or protocol["device"] not in {"cpu", "cuda"}
            or protocol["n"] != len(data) or data.keys() != roster.keys()):
        raise ValueError(f"Invalid expert feature receipt or roster for {split}")
    roster_receipt = one_named(protocol["inputs_sha256"], "chsims-roster-receipt.json")
    speaker.verify_inputs(protocol["inputs_sha256"], (roster_path,))
    roster_metadata = json.loads(roster_receipt.read_bytes())
    metadata_path = Path(roster_metadata["metadata"])
    speaker.verify_inputs({str(metadata_path): roster_metadata["metadata_sha256"]}, (metadata_path,))
    with metadata_path.open(encoding="utf-8-sig", newline="") as handle:
        annotation = {(row["video_id"], f"{row['video_id']}/{row['clip_id']}"): row
                      for row in csv.DictReader(handle) if row["mode"] == split}
    fields = (*MEDIA_ID, "media", "truth_audio", "truth_visual", "annotation_values", "condition", "transcript_sha256")
    labels = temporal_neutral_guard.LABELS
    for key, example in data.items():
        if (example["dataset"] != "chsims" or example["split"] != split or example["condition"] != NO_TEXT
                or example["transcript_sha256"] != temporal.EMPTY_TEXT_SHA256
                or example["run_id"] != receipt["id"] or not example["source"]
                or any(example[field] != roster[key][field] for field in fields)
                or any(example[field] not in labels for field in ("truth", "truth_audio", "truth_visual"))):
            raise ValueError(f"Invalid expert annotation or mismatched raw feature: {key}")
        source = annotation[example["source"], example["id"]]
        for field, column in (("truth", "label"), ("truth_audio", "label_A"), ("truth_visual", "label_V")):
            value = float(source[column])
            label = "negative" if value < 0 else "positive" if value > 0 else "neutral"
            if value != example["annotation_values"][field] or label != example[field]:
                raise ValueError(f"Expert target differs from the official annotation: {key}/{field}")
        if example["media_status"] == "decoded":
            temporal.check_windows(example, key)
            speaker.validate_speaker_replacement(example, example, key)
        elif (example["media_status"] != "decode_failed" or example["windows"] or example["duration_s"]
              or example["speaker_sync"]["status"] != "inconclusive"):
            raise ValueError(f"Invalid representation of a failed media decode: {key}")
    return ({item["sha256"] for item in data.values()},
            {(item["dataset"], item["source"]) for item in data.values()})


def calibration_data(pinned):
    files = list(map(Path, pinned))
    evidence = [path for path in files if path.suffix == ".jsonl" and "speaker_sync" in next(iter(rows(path)), {})]
    if len(evidence) != 1:
        raise ValueError("Dual-expert policy must pin its router-development speaker evidence")
    evidence = evidence[0]
    path = evidence.parent / "identity.json"
    if str(path.resolve()) not in pinned:
        raise ValueError("Dual-expert policy is missing the router-development capture receipt")
    receipt = json.loads(path.read_bytes())
    protocol = receipt["protocol"]
    baseline = [path for path in files if path.suffix == ".jsonl" and str(path.resolve()) in protocol["files"]
                and "guarded" in next(iter(rows(path)), {})]
    if len(baseline) != 1:
        raise ValueError("Dual-expert policy must pin the router-development comparisons")
    speaker.verify_inputs(protocol["files"], (baseline[0], speaker.CAPTURE_CODE, speaker.SYNC_CODE))
    data = observations(baseline[0], evidence)
    if (receipt["id"] != speaker.json_hash(protocol) or protocol["version"] != speaker.CAPTURE_VERSION
            or protocol["method"] != speaker.CAPTURE_METHOD or protocol["transcript"] != "empty / no recognition"
            or protocol["eligible_originals"] != len(data)
            or any(probe["run_id"] != receipt["id"] for _, probe in data)):
        raise ValueError("Router-development comparisons are inconsistent with their capture receipt")
    return ({row["sha256"] for row, _ in data}, {(row["dataset"], row["source"]) for row, _ in data})


def read_dual_policy(path):
    bundle = json.loads(path.read_bytes())
    expected = (dual_expert_guard.VERSION, digest(Path(dual_expert_guard.__file__)), digest(FIT_CODE))
    if (bundle["version"], bundle["code_sha256"], bundle["fit_code_sha256"]) != expected:
        raise ValueError("Dual-expert policy differs from its locked training and inference code")
    expert_inputs = bundle["expert_inputs_sha256"]
    router_inputs = bundle["calibration_inputs_sha256"]
    speaker.verify_inputs(expert_inputs, ())
    speaker.verify_inputs(router_inputs, ())
    train = read_expert_partition(expert_inputs, "train")
    valid = read_expert_partition(expert_inputs, "valid")
    calibration = calibration_data(router_inputs)
    merged = set(), set()
    for name, (hashes, sources) in (("expert_training", train), ("expert_validation", valid),
                                    ("calibration", calibration)):
        assert_set(name, bundle, hashes, sources)
        if merged[0] & hashes or merged[1] & sources:
            raise ValueError(f"Expert training, holdout, or router data share originals or sources: {name}")
        merged[0].update(hashes)
        merged[1].update(sources)
    policy = bundle["policy"]
    dual_expert_guard.validate_policy(policy)
    selected = policy["selected_cross_validated_trial"]
    qualified = bool(selected and selected["eligible"])
    decision = ("qualified_calibration" if qualified else
                "exploratory_failed_calibration" if selected else "disabled_no_support")
    if (policy["decision"] != decision
            or policy["router"]["min_expected_gain"] != (selected["threshold"] if selected else None)
            or selected is not None and
            policy["router"]["preserve_unanimous_neutral"] != selected["preserve_unanimous_neutral"]):
        raise ValueError("Dual-expert decision does not match the locked development trial")
    metadata = {
        "expert_training_originals": len(train[0]), "expert_training_sources": len(train[1]),
        "expert_validation_originals": len(valid[0]), "expert_validation_sources": len(valid[1]),
        "router_development_originals": len(calibration[0]), "router_development_sources": len(calibration[1]),
        "expert_validation_metrics": bundle["expert_validation_metrics"],
        "decision": policy["decision"], "selected_cross_validated_trial": selected,
    }
    return policy, *merged, metadata


def apply_candidate(groups, speaker_probes, policy, old_conflict_policy):
    known_errors = []
    for condition, items in groups.items():
        for item in items:
            key = identity(item)
            evidence = speaker_probes.get(key) if condition == NO_TEXT else None
            item[PRIOR] = item.pop("temporal_guard")
            item["speaker_sync"] = evidence["speaker_sync"] if evidence is not None else None
            fixed, unguarded = item[FIXED], item["unguarded"]
            bucket = av_conflict_guard.conflict_pattern(unguarded, evidence) if evidence else "no_review_candidate"
            item["evidence_bucket"] = bucket
            chosen = dual_expert_guard.review_dual_expert_prediction(condition, unguarded, fixed, evidence, policy)
            picked = chosen["label"], chosen["scores"]
            if picked != (fixed["label"], fixed["scores"]) and (
                condition != NO_TEXT or evidence is None or not temporal_neutral_guard.is_eligible(unguarded, fixed)
                or picked != (unguarded["label"], unguarded["scores"])
            ):
                raise ValueError(f"Dual-expert review bypassed incumbent protection outside a supported row: {key}")
            item[METHOD] = chosen
            if old_conflict_policy is None or evidence is None or item["truth"] != "neutral" or fixed["label"] != "neutral":
                continue
            old_conflict = av_conflict_guard.review_conflict_prediction(
                condition, unguarded, fixed, evidence, old_conflict_policy,
            )
            if old_conflict["label"] != "neutral":
                known_errors.append({
                    **{field: item[field] for field in MEDIA_ID},
                    FIXED: fixed["label"], PRIOR: item[PRIOR]["label"], "prior_balanced": old_conflict,
                    "evidence_bucket": bucket, METHOD: chosen,
                })
    return known_errors


def subgroup_summary(items):
    counts, reasons = defaultdict(Counter), defaultdict(Counter)
    for row in items:
        key = row["evidence_bucket"]
        result = counts[key]
        truth, baseline, revised = row["truth"], row[FIXED]["label"], row[METHOD]["label"]
        result["n"] += 1
        result[f"truth_{truth}"] += 1
        for name in (FIXED, PRIOR, METHOD):
            result[f"{name}_correct"] += row[name]["label"] == truth
        result["changed_vs_fixed"] += revised != baseline
        result["corrected_vs_fixed"] += revised != baseline and revised == truth
        result["broken_vs_fixed"] += revised != baseline and baseline == truth
        reasons[key][row[METHOD]["reason"]] += 1
    return {key: {**dict(value), "review_reasons": dict(reasons[key])} for key, value in sorted(counts.items())}


def expert_coverage(items):
    coverage = {name: Counter() for name in dual_expert_guard.MODALITIES}
    for row in items:
        if row["evidence_bucket"] == "no_review_candidate":
            continue
        estimates = row[METHOD].get("modal_predictions", {})
        for modality, counts in coverage.items():
            scores = estimates.get(modality)
            counts[max(scores, key=scores.get) if scores else "unavailable"] += 1
    return {name: dict(counts) for name, counts in coverage.items()}


def run(args):
    policy, hashes, sources, development = read_dual_policy(args.expert_policy)
    previous_balanced = None
    extra = ()
    if args.previous_balanced_policy:
        previous_balanced, other_hashes, other_sources = conflict.read_conflict_policy(args.previous_balanced_policy)
        hashes |= other_hashes
        sources |= other_sources
        extra = (args.previous_balanced_policy,)
    baseline, originals, prior, confirmed, temporal_policy, _, files = conflict.controls(args, hashes, sources)
    grouped = temporal.evaluate(baseline, originals, prior, {"temporal": temporal_policy})
    previous_errors = apply_candidate(grouped, confirmed, policy, previous_balanced)
    if args.previous_balanced_policy and len(previous_errors) != 14:
        raise ValueError("The prior balanced policy did not reproduce the known 14 neutral regressions")
    reports = {condition: speaker.summarize(items, (METHOD,), args.bootstrap)
               for condition, items in grouped.items()}
    reports[NO_TEXT]["evidence_subgroups"] = subgroup_summary(grouped[NO_TEXT])
    report = {
        "dataset": "mer2023", "official_split": "Test1 (MER-MULTI)", "originals": EXPECTED_CLIPS,
        "n": sum(map(len, grouped.values())), "class_support": EXPECTED_SUPPORT,
        "label_rule": "valence < 0 negative; valence = 0 neutral; valence > 0 positive",
        "bootstrap_draws": args.bootstrap, "bootstrap_seed": SEED,
        "bootstrap_unit": "paired original clip; shared movie sources are unverified",
        "development": development, "evidence_coverage": speaker.speaker_coverage(confirmed),
        "supervised_expert_output_coverage": expert_coverage(grouped[NO_TEXT]),
        "previous_balanced_neutral_errors": previous_errors,
        "previous_balanced_neutral_errors_recovered": (
            sum(row[METHOD]["label"] == "neutral" for row in previous_errors) if args.previous_balanced_policy else None
        ),
        "inputs_sha256": {str(path.resolve()): digest(path) for path in (
            *files, *extra, args.expert_policy, Path(__file__), Path(dual_expert_guard.__file__), FIT_CODE,
        )},
        "groups": reports,
        "acceptance": speaker.acceptance(reports, METHOD, policy["decision"] == "qualified_calibration"),
    }
    write_atomic(args.predictions, (item for items in grouped.values() for item in items), lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {report['n']} matched original-condition pairs with locked experts.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "baseline", "temporal-predictions", "temporal-policy", "speaker-predictions",
                 "speaker-policy", "expert-policy", "predictions", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--previous-balanced-policy", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if (args.bootstrap < 1 or args.predictions.resolve() == args.report.resolve()
            or any(path.exists() for path in (args.predictions, args.report))):
        parser.error("Choose two separate new outputs and a positive bootstrap size")
    run(args)


if __name__ == "__main__":
    main()
