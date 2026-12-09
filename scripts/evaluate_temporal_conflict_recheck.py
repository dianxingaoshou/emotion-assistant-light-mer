"""Re-evaluate a locked temporal conflict repair on the same four-input clips."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from emotion_assistant import temporal_neutral_guard
from scripts import evaluate_speaker_temporal_guard as speaker
from scripts import evaluate_temporal_neutral_guard as temporal
from scripts.evaluate_mer2023_negative_guard import (
    EXPECTED_SUPPORT, read_baseline_receipt, read_raw_baseline, read_roster,
)
from scripts.evaluate_modal_contribution import MEDIA_ID, SEED, digest, identity, rows, write_atomic


METHOD = "temporal_recheck"
PRIOR = "prior_temporal"
FIXED = "old_guarded"
NO_TEXT = temporal.NO_TEXT


def load_controls(args, development_hashes, development_sources):
    prior, old_hashes, old_sources = temporal.read_policy(args.temporal_policy)
    manifest, originals = read_roster(args.roster, development_hashes | old_hashes)
    if (development_sources | old_sources) & {(row["dataset"], row["source"]) for row in originals.values()}:
        raise ValueError("MER2023 includes a source used for policy development")
    baseline_receipt = args.baseline.parent / "identity.json"
    baseline_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    baseline = read_raw_baseline(args.baseline, manifest, baseline_id, profile)
    eligible = {key[:3] for key, row in baseline.items() if key[-1] == NO_TEXT
                and temporal_neutral_guard.is_eligible(row["unguarded"], row["guarded"])}
    temporal_receipt = args.temporal_predictions.parent / "identity.json"
    capture = temporal.read_probe_receipt(temporal_receipt, args.roster, args.baseline, len(eligible))
    probes = temporal.read_probes(args.temporal_predictions, originals, eligible, capture["id"])
    files = [args.roster, args.baseline, baseline_receipt, args.temporal_policy, args.temporal_predictions,
             temporal_receipt]
    confirmed = {}
    if args.speaker_predictions is not None:
        speaker_receipt = args.speaker_predictions.parent / "identity.json"
        synchronized = speaker.read_speaker_receipt(
            speaker_receipt, args.roster, args.baseline, args.temporal_predictions, len(originals), len(eligible),
        )
        confirmed = temporal.read_probes(args.speaker_predictions, originals, eligible, synchronized["id"])
        for key, candidate in confirmed.items():
            speaker.validate_speaker_replacement(candidate, probes[key], key)
        files.extend((args.speaker_predictions, speaker_receipt))
    grouped = temporal.evaluate(baseline, originals, probes, {"temporal": prior["policies"]["temporal"]})
    for items in grouped.values():
        for row in items:
            row[PRIOR] = row.pop("temporal_guard")
    return grouped, probes, confirmed, prior["policies"]["temporal"], files


def decision_pair(result):
    return result["label"], result["scores"]


def validate_recheck(row, proposed, evidence):
    fixed, prior, unguarded = row[FIXED], row[PRIOR], row["unguarded"]
    picked = decision_pair(proposed)
    if not isinstance(proposed.get("reason"), str) or not proposed["reason"]:
        raise ValueError(f"Temporal recheck decision has no reason: {identity(row)}")
    if picked == decision_pair(prior):
        return
    if (row["condition"] != NO_TEXT or evidence is None
            or not temporal_neutral_guard.is_eligible(unguarded, fixed)
            or picked not in (decision_pair(fixed), decision_pair(unguarded))):
        raise ValueError(f"Temporal recheck departed from the matched locked predictions: {identity(row)}")


def historical_effects(items):
    history = []
    by_label = {label: Counter() for label in EXPECTED_SUPPORT}
    for row in items:
        truth = row["truth"]
        old, prior, new = (row[name]["label"] for name in (FIXED, PRIOR, METHOD))
        protection = by_label[truth]
        if prior == truth and old != truth:
            protection["previous_gain_retained" if new == truth else "previous_gain_lost"] += 1
        if old != truth and prior != truth and new == truth:
            protection["new_gain"] += 1
        if old == truth and prior != truth:
            protection["previous_error_recovered" if new == truth else "previous_error_retained"] += 1
            if truth == "neutral":
                history.append({
                    **{field: row[field] for field in MEDIA_ID},
                    FIXED: row[FIXED], PRIOR: row[PRIOR], METHOD: row[METHOD],
                    "recovered": new == truth,
                })
        if old == prior == truth and new != truth:
            protection["new_error"] += 1
    return history, {label: dict(counts) for label, counts in by_label.items()}


def validate_development(bundle, hashes, sources):
    policy, checks = bundle["policy"], bundle["development_validation"]
    tuning = {tuple(group) for group in checks["tuning_sources"]}
    held = {tuple(group) for group in checks["held_sources"]}
    external = {tuple(group) for group in checks.get("external_risk_sources", ())}
    if (not tuning or not held or tuning & held or (tuning | held) & external
            or (tuning | held | external) != sources
            or bool(external) != ("external_risk_archive" in checks)):
        raise ValueError("The patch does not attest disjoint development source groups")
    phases = ("tuning", "held", "held_source_excluded_shadow")
    if external:
        phases += ("external_risk_archive",)
    total = checks["tuning"]["n"] + checks["held"]["n"] + checks.get("external_risk_archive", {}).get("n", 0)
    qualified = all(checks[part]["eligible"] for part in phases)
    if (total != len(hashes) or checks["held"]["n"] != checks["held_source_excluded_shadow"]["n"]
            or checks["tuning"] != policy["selected_development_trial"]
            or qualified != (policy["decision"] == "qualified_calibration")):
        raise ValueError("The patch decision does not match the locked source-held-out checks")


def load_locked_policy(path, new_guard):
    bundle = json.loads(path.read_bytes())
    if bundle["version"] != new_guard.VERSION or bundle["code_sha256"] != digest(Path(new_guard.__file__)):
        raise ValueError("Temporal revision policy differs from locked code")
    fitter = Path(__file__).with_name("fit_temporal_conflict_recheck.py")
    if bundle["fit_code_sha256"] != digest(fitter):
        raise ValueError("Temporal revision policy differs from locked fitting code")
    pinned = bundle["calibration_inputs_sha256"]
    speaker.verify_inputs(pinned, ())
    hashes = set(bundle["calibration_sha256"])
    sources = {tuple(group) for group in bundle["calibration_sources"]}
    if (not hashes or not all(speaker.is_hash(key) for key in hashes) or not sources
            or any(len(group) != 2 or not all(group) or group[0] == "mer2023" for group in sources)):
        raise ValueError("Expected locked non-MER2023 calibration originals and source groups")
    matched, matched_sources = set(), set()
    for name in pinned:
        original = Path(name)
        if original.suffix != ".jsonl":
            continue
        for sample in rows(original):
            if all(field in sample for field in ("dataset", "source", "sha256")):
                matched.add(sample["sha256"])
                matched_sources.add((sample["dataset"], sample["source"]))
    if matched != hashes or matched_sources != sources:
        raise ValueError("Attested calibration media or sources do not match their frozen evidence rows")
    policy = bundle["policy"]
    new_guard.validate_policy(policy)
    validate_development(bundle, hashes, sources)
    return bundle, policy, hashes, sources


def run(args):
    from emotion_assistant import temporal_conflict_recheck as new_guard

    bundle, policy, hashes, sources = load_locked_policy(args.recheck_policy, new_guard)
    if policy["recovery_margin"] is not None and args.speaker_predictions is None:
        raise ValueError("This locked patch with polar recovery requires validated speaker evidence")
    groups, probes, confirmed, previous_policy, files = load_controls(args, hashes, sources)
    if policy["prior_temporal"] != previous_policy:
        raise ValueError("The patch was not calibrated against the frozen temporal control")
    for condition, items in groups.items():
        for row in items:
            key = identity(row)
            probe = probes.get(key) if condition == NO_TEXT else None
            aligned = confirmed.get(key) if condition == NO_TEXT else None
            revised = new_guard.review_prediction(
                condition, row["unguarded"], row[FIXED], row[PRIOR], probe, policy, speaker_probe=aligned,
            )
            validate_recheck(row, revised, probe)
            row[METHOD] = revised
    histories, tradeoffs = historical_effects(groups[NO_TEXT])
    if len(histories) != 2:
        raise ValueError("The frozen temporal baseline no longer reproduces the two known neutral errors")
    summaries = {condition: speaker.summarize(items, (METHOD,), args.bootstrap)
                 for condition, items in groups.items()}
    acceptance = speaker.acceptance(summaries, METHOD, policy["decision"] == "qualified_calibration")
    no_text_metrics = summaries[NO_TEXT]["arms"]
    same_or_better = all(no_text_metrics[METHOD][name] >= no_text_metrics[PRIOR][name]
                         for name in ("accuracy", "macro_f1"))
    acceptance["accuracy_and_macro_f1_not_worse_than_prior_temporal"] = same_or_better
    acceptance["qualified"] = acceptance["qualified"] and same_or_better
    report = {
        "dataset": "mer2023",
        "official_split": "Test1 (MER-MULTI)",
        "originals": len(groups[NO_TEXT]),
        "n": sum(map(len, groups.values())),
        "class_support": EXPECTED_SUPPORT,
        "label_rule": "valence < 0 negative; valence = 0 neutral; valence > 0 positive",
        "bootstrap_draws": args.bootstrap,
        "bootstrap_unit": "paired original clip; shared movie sources are unverified",
        "bootstrap_seed": SEED,
        "calibration_originals": len(hashes),
        "calibration_sources": len(sources),
        "calibration_decision": policy["decision"],
        "selected_development_trial": policy["selected_development_trial"],
        "held_source_development": bundle["development_validation"],
        "original_temporal_evidence": temporal.evidence_support(probes),
        "speaker_confirmed_evidence": speaker.speaker_coverage(confirmed) if confirmed else None,
        "known_lost_neutrals": histories,
        "known_lost_neutrals_recovered": sum(row["recovered"] for row in histories),
        "no_text_prior_gain_retention": tradeoffs,
        "inputs_sha256": {str(path.resolve()): digest(path) for path in (
            *files, args.recheck_policy, Path(new_guard.__file__), Path(__file__),
            Path(__file__).with_name("fit_temporal_conflict_recheck.py"),
        )},
        "groups": summaries,
        "acceptance": acceptance,
    }
    write_atomic(args.predictions, (row for items in groups.values() for row in items), lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {report['n']} locked original-condition pairs, with {len(probes)} temporal probes.",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "baseline", "temporal-predictions", "temporal-policy", "recheck-policy",
                 "predictions", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--speaker-predictions", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if (args.bootstrap < 1 or args.predictions.resolve() == args.report.resolve()
            or any(path.exists() for path in (args.predictions, args.report))):
        parser.error("Choose two separate new outputs and a positive bootstrap size")
    run(args)


if __name__ == "__main__":
    main()
