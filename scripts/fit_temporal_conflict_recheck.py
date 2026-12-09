"""Select a counterfactual recheck on external clips and verify on held video sources."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from emotion_assistant import temporal_conflict_recheck as recheck
from emotion_assistant import temporal_neutral_guard as temporal
from scripts.evaluate_modal_contribution import digest, identity, write_atomic
from scripts.evaluate_speaker_temporal_guard import validate_speaker_replacement
from scripts.evaluate_temporal_neutral_guard import read_policy
from scripts.fit_temporal_neutral_guard import fit_mode, observations


LABELS = ("negative", "neutral", "positive")
NEUTRAL_MARGINS = (0., .10, .20, .30)
RECOVERY_MARGINS = (None, .10, .25)
FACE_MARGIN_SPANS = (None, .15, .30)


def load_calibration(baseline, timed, speaker):
    archived = observations(baseline, timed)
    synchronized = {identity(row): probe for row, probe in observations(baseline, speaker)}
    records = []
    for row, probe in archived:
        key = identity(row)
        verified = synchronized[key]
        validate_speaker_replacement(verified, probe, key)
        records.append((row, probe, verified))
    return records


def source_split(records):
    groups_by_dataset = defaultdict(set)
    for row, _, _ in records:
        groups_by_dataset[row["dataset"]].add(row["source"])
    held_sources = set()
    for dataset, sources in groups_by_dataset.items():
        ordered = sorted(sources, key=lambda source: sha256(
            f"temporal-recheck-holdout-v1/{dataset}/{source}".encode()).digest())
        held_sources.update((dataset, source) for source in ordered[:max(1, len(ordered) // 3)])
    tuning, held = [], []
    for record in records:
        row = record[0]
        target = held if (row["dataset"], row["source"]) in held_sources else tuning
        target.append(record)
    return tuning, held


def attach_prior(records, prior):
    assigned = []
    for row, probe, speaker in records:
        previous = temporal.review_prediction("no_text", row["unguarded"], row["guarded"], probe, prior)
        assigned.append((row, probe, speaker, previous))
    return assigned


def score(rows, policy):
    changes, corrected, broken = Counter(), Counter(), Counter()
    old_correct, new_correct, fixed_correct = Counter(), Counter(), Counter()
    by_dataset = defaultdict(Counter)
    affected = set()
    for row, probe, speaker, previous in rows:
        prior_label = previous["label"]
        truth = row["truth"]
        result = recheck.review_prediction("no_text", row["unguarded"], row["guarded"],
                                          previous, probe, policy, speaker_probe=speaker)
        actual = result["label"]
        old_correct[truth] += prior_label == truth
        new_correct[truth] += actual == truth
        fixed_correct[truth] += row["guarded"]["label"] == truth
        if prior_label == actual:
            continue
        affected.add((row["dataset"], row["source"]))
        changes[result["reason"]] += 1
        corrected[truth] += actual == truth
        broken[truth] += prior_label == truth
        by_dataset[row["dataset"]][truth] += int(actual == truth) - int(prior_label == truth)
    delta = {label: new_correct[label] - old_correct[label] for label in LABELS}
    passes = (delta["neutral"] > 0 and all(value >= 0 for value in delta.values())
              and new_correct["neutral"] >= fixed_correct["neutral"]
              and sum(delta.values()) > 0 and len(affected) >= 2
              and all(sum(counts.values()) >= 0 for counts in by_dataset.values()))
    return {"n": len(rows), "changed": sum(changes.values()), "reasons": dict(changes), "affected_sources": len(affected),
            "corrected": {label: corrected[label] for label in LABELS},
            "broken": {label: broken[label] for label in LABELS}, "correct_delta": delta,
            "fixed_correct": dict(fixed_correct), "prior_correct": dict(old_correct), "new_correct": dict(new_correct),
            "net_correct": sum(delta.values()),
            "by_dataset_delta": {name: dict(counts) for name, counts in sorted(by_dataset.items())},
            "eligible": passes}


def candidates(prior):
    for pattern, margin, same_window, face_span, recovery in product(
            recheck.VOICE_VARIANTS, NEUTRAL_MARGINS, (False, True), FACE_MARGIN_SPANS, RECOVERY_MARGINS):
        if pattern == "off" and (margin or same_window or face_span is not None or recovery is None):
            continue
        yield {"version": recheck.VERSION, "prior_temporal": prior,
               "veto": {"pattern": pattern, "margin": margin, "require_matching_face_window": same_window,
                        "max_face_margin_span": face_span},
               "recovery_margin": recovery}


def select_policy(records, prior):
    tuning, held = source_split(records)
    fit_rows = attach_prior(tuning, prior)
    trials = [(policy, score(fit_rows, policy)) for policy in candidates(prior)]
    active = [(policy, trial) for policy, trial in trials if trial["changed"] and trial["corrected"]["neutral"]]
    qualified = [(policy, trial) for policy, trial in active if trial["eligible"]]

    def priority(item):
        policy, result = item
        delta = result["correct_delta"]
        return (delta["neutral"] * 2 + delta["negative"], result["net_correct"], -result["broken"]["negative"],
                policy["recovery_margin"] is None, policy["veto"]["require_matching_face_window"])

    fallback = {"version": recheck.VERSION, "prior_temporal": prior,
                "veto": {"pattern": "off", "margin": 0., "require_matching_face_window": False,
                         "max_face_margin_span": None},
                "recovery_margin": None}
    selected, selected_tuning = max(qualified or active, key=priority, default=(fallback, score(fit_rows, fallback)))
    frozen_held = score(attach_prior(held, prior), selected)
    source_excluded_prior = fit_mode([(row, probe) for row, probe, _ in tuning], "temporal")
    shadow_held = score(attach_prior(held, source_excluded_prior), {**selected, "prior_temporal": source_excluded_prior})
    decision = ("qualified_calibration" if selected_tuning["eligible"] and frozen_held["eligible"]
                and shadow_held["eligible"] else "exploratory_failed_calibration" if active else "disabled_no_support")
    checks = {"tuning": selected_tuning, "held": frozen_held, "held_source_excluded_shadow": shadow_held,
              "tuning_sources": sorted({(row["dataset"], row["source"]) for row, _, _ in tuning}),
              "held_sources": sorted({(row["dataset"], row["source"]) for row, _, _ in held}),
              "base_policy_note": ("The published frozen temporal weights previously used these CH/CMMA archives. "
                                   "The shadow base refits on the tuning source groups only."),
              "tuning_trial_count": len(trials)}
    policy = {**selected, "decision": decision, "selected_development_trial": selected_tuning}
    return policy, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "temporal-predictions", "speaker-predictions", "temporal-policy", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--external-risk-validation", type=Path)
    args = parser.parse_args()
    if args.policy.exists():
        parser.error("Temporal recheck policy is already locked")
    prior, media_hashes, sources = read_policy(args.temporal_policy)
    records = load_calibration(args.baseline, args.temporal_predictions, args.speaker_predictions)
    if (media_hashes != {row["sha256"] for row, _, _ in records}
            or sources != {(row["dataset"], row["source"]) for row, _, _ in records}):
        raise ValueError("Temporal recheck development files do not match the declared external original sources")
    frozen_prior = prior["policies"]["temporal"]
    policy, checks = select_policy(records, frozen_prior)
    files = [args.baseline, args.temporal_predictions, args.speaker_predictions, args.temporal_policy,
             args.temporal_predictions.parent / "identity.json", args.speaker_predictions.parent / "identity.json"]
    if args.external_risk_validation is not None:
        directory = args.external_risk_validation
        baseline = directory / "baseline.jsonl"
        timed = directory / "timed/predictions.jsonl"
        speaker = directory / "speaker/predictions.jsonl"
        provenance = directory / "provenance.json"
        archive = json.loads(provenance.read_bytes())
        pinned = archive["file_sha256"]
        if (str(baseline.resolve()) not in pinned
                or any(digest(Path(path)) != expected for path, expected in pinned.items())
                or archive["maximum_forward_score_delta_on_selected_20"] > archive["forward_replay_tolerance"]):
            raise ValueError("The exact old-teacher reconstitution failed its archived replay checks")
        external = load_calibration(baseline, timed, speaker)
        hashes = {row["sha256"] for row, _, _ in external}
        external_sources = {(row["dataset"], row["source"]) for row, _, _ in external}
        if hashes & media_hashes or external_sources & sources:
            raise ValueError("Independent validation shares archived calibration sources or originals")
        checks["external_risk_archive"] = score(attach_prior(external, frozen_prior), policy)
        checks["external_risk_sources"] = sorted(external_sources)
        if policy["decision"] == "qualified_calibration" and not checks["external_risk_archive"]["eligible"]:
            policy["decision"] = "exploratory_failed_calibration"
        media_hashes |= hashes
        sources |= external_sources
        files.extend((baseline, timed, speaker, timed.parent / "identity.json", speaker.parent / "identity.json",
                      provenance))
    recheck.validate_policy(policy)
    bundle = {"version": recheck.VERSION, "code_sha256": digest(Path(recheck.__file__)),
              "fit_code_sha256": digest(Path(__file__)), "policy": policy, "development_validation": checks,
              "calibration_sha256": sorted(media_hashes), "calibration_sources": sorted(sources),
              "calibration_inputs_sha256": {str(path.resolve()): digest(path) for path in files}}
    write_atomic(args.policy, bundle)
    phases = ("tuning", "held", "held_source_excluded_shadow", "external_risk_archive")
    print(json.dumps({"decision": policy["decision"], "veto": policy["veto"], "recovery": policy["recovery_margin"],
                      **{name: checks[name] for name in phases if name in checks}}), flush=True)


if __name__ == "__main__":
    main()
