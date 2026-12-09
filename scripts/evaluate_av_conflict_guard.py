"""Evaluate a locked audio-visual conflict policy on MER2023 Test1."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from emotion_assistant import av_conflict_guard, temporal_neutral_guard
from scripts import evaluate_speaker_temporal_guard as speaker
from scripts import evaluate_temporal_neutral_guard as temporal
from scripts.evaluate_mer2023_negative_guard import (
    EXPECTED_CLIPS, EXPECTED_SUPPORT, read_baseline_receipt, read_raw_baseline, read_roster,
)
from scripts.evaluate_modal_contribution import SEED, digest, identity, rows, write_atomic
from scripts.fit_temporal_neutral_guard import observations


NO_TEXT = temporal.NO_TEXT
CONTROL = "speaker_calibrated"
METHOD = "av_conflict"
FIT_CODE = Path(__file__).with_name("fit_av_conflict_guard.py")


def subgroup_comparison(items):
    counts, reasons = defaultdict(Counter), defaultdict(Counter)
    for item in items:
        bucket = item["evidence_bucket"]
        result = counts[bucket]
        truth = item["truth"]
        active = item[METHOD]["label"]
        protected = item["old_guarded"]["label"]
        result["n"] += 1
        result[f"truth_{truth}"] += 1
        for arm in ("old_guarded", "prior_temporal", CONTROL, METHOD):
            result[f"{arm}_correct"] += item[arm]["label"] == truth
        changed = active != protected
        result["changed_vs_fixed"] += changed
        result["corrected_vs_fixed"] += changed and active == truth
        result["broken_vs_fixed"] += changed and protected == truth
        if changed:
            result[f"changed_to_{active}"] += 1
        reasons[bucket][item[METHOD]["reason"]] += 1
    return {bucket: {**dict(counts[bucket]), "conflict_review_reasons": dict(reasons[bucket])}
            for bucket in sorted(counts)}


def evaluate_arms(baseline, originals, prior_probes, speaker_probes, prior_policy, speaker_policy, conflict_policy):
    groups = temporal.evaluate(baseline, originals, prior_probes, {"temporal": prior_policy})
    for condition, items in groups.items():
        for item in items:
            key = identity(item)
            confirmed = speaker_probes.get(key) if condition == NO_TEXT else None
            item["prior_temporal"] = item.pop("temporal_guard")
            item["speaker_sync"] = confirmed["speaker_sync"] if confirmed is not None else None
            item["evidence_bucket"] = (av_conflict_guard.conflict_pattern(item["unguarded"], confirmed)
                                       if confirmed is not None else "no_review_candidate")
            item[CONTROL] = speaker.checked_review(condition, item, confirmed, speaker_policy)
            fixed = item["old_guarded"]
            unguarded = item["unguarded"]
            chosen = av_conflict_guard.review_conflict_prediction(condition, unguarded, fixed, confirmed,
                                                                  conflict_policy)
            picked = chosen["label"], chosen["scores"]
            if picked != (fixed["label"], fixed["scores"]) and (
                condition != NO_TEXT or confirmed is None
                or not temporal_neutral_guard.is_eligible(unguarded, fixed)
                or picked != (unguarded["label"], unguarded["scores"])
            ):
                raise ValueError(f"Conflict review modified an unsupported observation: {key}/{condition}")
            item[METHOD] = chosen
    return groups


def summaries(grouped, draws):
    result = {}
    for condition, items in grouped.items():
        group = speaker.summarize(items, (CONTROL, METHOD), draws)
        key = f"{METHOD}_vs_{CONTROL}"
        group["paired"][key] = speaker.comparison(items, METHOD, draws, control=CONTROL)["paired"][key]
        if condition == NO_TEXT:
            group["evidence_subgroups"] = subgroup_comparison(items)
        result[condition] = group
    return result


def controls(args, development_hashes, development_sources):
    previous_policy, old_hashes, old_sources = temporal.read_policy(args.temporal_policy)
    speaker_policy, speaker_hashes, speaker_sources = speaker.load_speaker_policy(args.speaker_policy)
    hashes = development_hashes | old_hashes | speaker_hashes
    sources = development_sources | old_sources | speaker_sources
    manifest, originals = read_roster(args.roster, hashes)
    if sources & {(row["dataset"], row["source"]) for row in originals.values()}:
        raise ValueError("MER2023 shares a source with calibration")

    baseline_receipt = args.baseline.parent / "identity.json"
    baseline_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    baseline = read_raw_baseline(args.baseline, manifest, baseline_id, profile)
    eligible = {key[:3] for key, row in baseline.items() if key[-1] == NO_TEXT
                and temporal_neutral_guard.is_eligible(row["unguarded"], row["guarded"])}
    prior_receipt = args.temporal_predictions.parent / "identity.json"
    prior_capture = temporal.read_probe_receipt(prior_receipt, args.roster, args.baseline, len(eligible))
    prior_probes = temporal.read_probes(args.temporal_predictions, originals, eligible, prior_capture["id"])
    speaker_receipt = args.speaker_predictions.parent / "identity.json"
    speaker_capture = speaker.read_speaker_receipt(
        speaker_receipt, args.roster, args.baseline, args.temporal_predictions, len(originals), len(eligible),
    )
    speaker_probes = temporal.read_probes(args.speaker_predictions, originals, eligible, speaker_capture["id"])
    for key, probe in speaker_probes.items():
        speaker.validate_speaker_replacement(probe, prior_probes[key], key)
    files = (args.roster, args.baseline, baseline_receipt, args.temporal_predictions, prior_receipt,
             args.temporal_policy, args.speaker_predictions, speaker_receipt, args.speaker_policy)
    return (baseline, originals, prior_probes, speaker_probes, previous_policy["policies"]["temporal"],
            speaker_policy, files)


def read_conflict_policy(path):
    bundle = json.loads(path.read_bytes())
    expected = (av_conflict_guard.VERSION, digest(Path(av_conflict_guard.__file__)), digest(FIT_CODE))
    actual = bundle["version"], bundle["code_sha256"], bundle["fit_code_sha256"]
    if actual != expected:
        raise ValueError("Conflict prediction and calibration code differ from the locked policy")
    pinned = bundle["calibration_inputs_sha256"]
    speaker.verify_inputs(pinned, ())
    inputs = [Path(name) for name in pinned if Path(name).suffix == ".jsonl"]
    evidence_inputs = [item for item in inputs if "speaker_sync" in next(iter(rows(item)), {})]
    if len(evidence_inputs) != 1:
        raise ValueError("Conflict policy must pin one speaker evidence file")
    evidence = evidence_inputs[0]
    receipt_path = evidence.parent / "identity.json"
    # The speaker receipt itself identifies the original development baseline.
    receipt = json.loads(receipt_path.read_bytes())
    baseline_inputs = [candidate for candidate in inputs if candidate != evidence
                       and str(candidate.resolve()) in receipt["protocol"]["files"]
                       and "guarded" in next(iter(rows(candidate)), {})]
    if len(baseline_inputs) != 1 or str(receipt_path.resolve()) not in pinned:
        raise ValueError("Conflict policy must pin the development baseline and speaker receipt")
    baseline = baseline_inputs[0]
    protocol = receipt["protocol"]
    speaker.verify_inputs(protocol["files"], (baseline, speaker.CAPTURE_CODE, speaker.SYNC_CODE))
    data = observations(baseline, evidence)
    if (receipt["id"] != speaker.json_hash(protocol) or protocol["version"] != speaker.CAPTURE_VERSION
            or protocol["method"] != speaker.CAPTURE_METHOD or protocol["transcript"] != "empty / no recognition"
            or len(data) != protocol["eligible_originals"]
            or any(probe["run_id"] != receipt["id"] for _, probe in data)):
        raise ValueError("Conflict calibration data do not match their speaker capture receipt")
    hashes = {record["sha256"] for record, _ in data}
    sources = {(record["dataset"], record["source"]) for record, _ in data}
    if hashes != set(bundle["calibration_sha256"]) or sources != set(map(tuple, bundle["calibration_sources"])):
        raise ValueError("Conflict policy requires locked, source-independent development data")
    policy = bundle["policy"]
    av_conflict_guard.validate_policy(policy)
    trial = policy["selected_cross_validated_trial"]
    decision = ("qualified_calibration" if trial and trial["eligible"] else
                "exploratory_failed_calibration" if trial else "disabled_no_support")
    if (policy["decision"] != decision
            or policy["min_expected_gain"] != (trial["min_expected_gain"] if trial else None)):
        raise ValueError("Conflict policy does not match its selected development trial")
    return policy, hashes, sources


def write_report(args, grouped, probe_rows, previous_probes, previous_policy, policy, calibration_size, files):
    groups = summaries(grouped, args.bootstrap)
    previous_errors = speaker.two_previous_neutral_errors(
        grouped[NO_TEXT], (CONTROL, METHOD), previous_probes, previous_policy,
    )
    if len(previous_errors) != 2:
        raise ValueError("The locked prior experiment no longer reproduces the two known neutral regressions")
    buckets = {identity(row): row["evidence_bucket"] for row in grouped[NO_TEXT]}
    for error in previous_errors:
        error["evidence_bucket"] = buckets[identity(error)]
    report = {
        "dataset": "mer2023",
        "official_split": "Test1 (MER-MULTI)",
        "originals": EXPECTED_CLIPS,
        "n": sum(map(len, grouped.values())),
        "class_support": EXPECTED_SUPPORT,
        "label_rule": "valence < 0 negative; valence = 0 neutral; valence > 0 positive",
        "bootstrap_draws": args.bootstrap,
        "bootstrap_unit": "paired original clip; shared movie sources are unverified",
        "bootstrap_seed": SEED,
        "calibration_originals": calibration_size,
        "calibration_decision": policy["decision"],
        "selected_development_trial": policy["selected_cross_validated_trial"],
        "evidence_coverage": speaker.speaker_coverage(probe_rows),
        "known_prior_neutral_errors": previous_errors,
        "inputs_sha256": {str(path.resolve()): digest(path) for path in (*files, Path(__file__))},
        "groups": groups,
        "acceptance": speaker.acceptance(groups, METHOD, policy["decision"] == "qualified_calibration"),
    }
    write_atomic(args.predictions, (item for items in grouped.values() for item in items), lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {report['n']} matched original-condition pairs; "
          f"{len(probe_rows)} clips have archived speaker evidence.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "baseline", "temporal-predictions", "temporal-policy", "speaker-predictions",
                 "speaker-policy", "conflict-policy", "predictions", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if (args.bootstrap < 1 or args.predictions.resolve() == args.report.resolve()
            or any(path.exists() for path in (args.predictions, args.report))):
        parser.error("Choose two separate new outputs and a positive bootstrap size")

    policy, hashes, sources = read_conflict_policy(args.conflict_policy)
    baseline, originals, prior, confirmed, earlier_policy, speaker_policy, files = controls(args, hashes, sources)
    grouped = evaluate_arms(baseline, originals, prior, confirmed, earlier_policy, speaker_policy, policy)
    write_report(args, grouped, confirmed, prior, earlier_policy, policy, len(hashes),
                 (*files, args.conflict_policy, Path(av_conflict_guard.__file__), FIT_CODE))


if __name__ == "__main__":
    main()
