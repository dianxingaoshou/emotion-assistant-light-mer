"""Score speaker-confirmed temporal review on the locked MER2023 Test1 clips."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from emotion_assistant import speaker_temporal_guard, temporal_neutral_guard
from scripts import evaluate_temporal_neutral_guard as previous
from scripts.benchmark_wemm_light_mer import json_hash
from scripts.evaluate_mer2023_negative_guard import (
    EXPECTED_CLIPS, EXPECTED_SUPPORT, read_baseline_receipt, read_raw_baseline, read_roster,
)
from scripts.evaluate_modal_contribution import MEDIA_ID, SEED, digest, identity, rows, write_atomic
from scripts.evaluate_no_text_neutral_review import is_hash
from scripts.fit_temporal_neutral_guard import observations


CAPTURE_VERSION = "speaker-temporal-evidence-v1"
CAPTURE_METHOD = "LR-ASD AVA / unique synchronized face track"
NO_TEXT = previous.NO_TEXT
REPO = Path(__file__).resolve().parents[1]
CAPTURE_CODE = Path(__file__).with_name("capture_speaker_temporal_evidence.py")
SYNC_CODE = REPO / "emotion_assistant" / "active_speaker_sync.py"
FIT_CODE = Path(__file__).with_name("fit_speaker_temporal_guard.py")
AUDIO_FIELDS = ("start_s", "end_s", "audio", "audio_quality", "audio_info")


def verify_inputs(pinned, required):
    if not isinstance(pinned, dict) or not pinned:
        raise ValueError("The receipt does not pin any input files")
    for path in required:
        if str(path.resolve()) not in pinned:
            raise ValueError(f"Receipt is missing required input: {path}")
    for name, expected in pinned.items():
        path = Path(name)
        if not path.is_absolute() or not is_hash(expected) or digest(path) != expected:
            raise ValueError(f"Input changed after the receipt was written: {path}")


def read_speaker_receipt(path, roster, baseline, old_probes, originals, eligible):
    receipt = json.loads(path.read_bytes())
    protocol = receipt["protocol"]
    if (receipt["id"] != json_hash(protocol) or protocol["version"] != CAPTURE_VERSION
            or protocol["method"] != CAPTURE_METHOD or protocol["transcript"] != "empty / no recognition"
            or protocol["device"] not in {"cpu", "cuda"} or protocol["originals"] != originals
            or protocol["eligible_originals"] != eligible):
        raise ValueError("Speaker evidence receipt does not identify the expected no-text capture")
    verify_inputs(protocol["files"], (roster, baseline, old_probes, old_probes.parent / "identity.json",
                                      CAPTURE_CODE, SYNC_CODE))
    return receipt


def validate_speaker_replacement(probe, old, key):
    if probe["duration_s"] != old["duration_s"]:
        raise ValueError(f"Speaker result has a different original duration: {key}")
    sync = probe["speaker_sync"]
    status, track = sync["status"], sync["confirmed_track"]
    retained = [candidate for candidate in sync["tracks"] if candidate["id"] == track]
    if (status not in {"confirmed", "inconclusive"} or (status == "confirmed") != (track is not None)
            or sync["method"] != CAPTURE_METHOD
            or track is not None and (len(retained) != 1 or sync["qualified_frames"] < 1
                                       or retained[0]["qualified_frames"] != sync["qualified_frames"])
            or track is None and sync["qualified_frames"] != 0):
        raise ValueError(f"Invalid speaker confirmation: {key}")
    for index, (window, untouched) in enumerate(zip(probe["windows"], old["windows"], strict=True)):
        if any(window[field] != untouched[field] for field in AUDIO_FIELDS):
            raise ValueError(f"Speaker substitution changed a frozen audio window: {key}, window {index}")
        info = window["visual_info"]
        used_track, face_times = info["speaker_track"], info["speaker_frame_times"]
        if ((used_track is not None and used_track != track)
                or not isinstance(face_times, list)
                or any(not previous.bounded(time, window["end_s"]) or time < window["start_s"] for time in face_times)
                or (window["visual"] is not None and (status != "confirmed" or used_track != track or not face_times))):
            raise ValueError(f"Face evidence used an unconfirmed speaker track: {key}, window {index}")


def checked_review(condition, row, evidence, policy):
    guarded, unguarded = row["old_guarded"], row["unguarded"]
    selected = speaker_temporal_guard.review_speaker_prediction(condition, unguarded, guarded, evidence, policy)
    picked = selected["label"], selected["scores"]
    if picked != (guarded["label"], guarded["scores"]) and (
        condition != NO_TEXT or evidence is None or picked != (unguarded["label"], unguarded["scores"])
        or not temporal_neutral_guard.is_eligible(unguarded, guarded)
    ):
        raise ValueError(f"Speaker review bypassed frozen protection outside an eligible no-text row: {identity(row)}")
    return selected


def comparison(items, candidate, draws, control="prior_temporal"):
    # The prior evaluator already implements the same paired-clip bootstrap and transition accounting.
    frozen_arms = [{**item, "static_guard": item[control], "temporal_guard": item[candidate]}
                   for item in items]
    result = previous.summaries(frozen_arms, draws)
    renaming = {"old_guarded": "old_guarded", "static_guard": control, "temporal_guard": candidate}
    pairs = {}
    for name, values in result["paired"].items():
        second, first = name.split("_vs_", 1)
        pairs[f"{renaming[second]}_vs_{renaming[first]}"] = values
    return {
        "n": result["n"],
        "old_neutral_rescues": result["old_neutral_rescues"],
        "clips_with_fresh_speaker_evidence": result["clips_with_fresh_temporal_evidence"],
        "arms": {renaming[name]: values for name, values in result["arms"].items()},
        "review_reasons": {renaming[name]: values for name, values in result["review_reasons"].items()},
        "paired": pairs,
    }


def summarize(items, candidates, draws):
    result = {}
    for candidate in candidates:
        audit = comparison(items, candidate, draws)
        for field, values in audit.items():
            if isinstance(values, dict):
                result.setdefault(field, {}).update(values)
            else:
                result[field] = values
    if "speaker_frozen" in candidates and "speaker_calibrated" in candidates:
        pair = "speaker_calibrated_vs_speaker_frozen"
        result["paired"][pair] = comparison(items, "speaker_calibrated", draws, control="speaker_frozen")["paired"][pair]
    return result


def two_previous_neutral_errors(items, candidates, prior_probes, prior_policy):
    errors = []
    for row in items:
        if (row["truth"] != "neutral" or row["old_guarded"]["label"] != "neutral"
                or row["prior_temporal"]["label"] == "neutral"):
            continue
        evidence = prior_probes[identity(row)]
        counterfactuals = {}
        for name in temporal_neutral_guard.MODALITIES:
            absent = {**evidence, "windows": [
                {**window, name: None, f"{name}_quality": 0.0} for window in evidence["windows"]
            ]}
            counterfactuals[f"without_{name}"] = temporal_neutral_guard.review_prediction(
                NO_TEXT, row["unguarded"], row["old_guarded"], absent, prior_policy,
            )
        errors.append({
            **{field: row[field] for field in MEDIA_ID},
            "previous_unprotected_polarity": row["unguarded"]["label"],
            "previous_temporal": row["prior_temporal"],
            "old_guarded": row["old_guarded"]["label"],
            "speaker_sync": row["speaker_sync"],
            "candidate_predictions": {name: row[name] for name in candidates},
            "previous_temporal_counterfactuals": counterfactuals,
        })
    return errors


def speaker_coverage(probes):
    count = Counter(row["speaker_sync"]["status"] for row in probes.values())
    return {"clips_by_status": dict(count), "condition": NO_TEXT, "eligible_originals": len(probes),
            **previous.evidence_support(probes)}


def acceptance(condition_groups, candidate, external_qualified):
    no_text = condition_groups[NO_TEXT]
    proposed = no_text["arms"][candidate]
    prior = no_text["arms"]["prior_temporal"]
    old = no_text["arms"]["old_guarded"]
    paired = no_text["paired"][f"{candidate}_vs_old_guarded"]
    criteria = {
        "external_calibration_qualified": external_qualified,
        "neutral_recall_retained": proposed["neutral_recall"] >= old["neutral_recall"],
        "negative_recall_gain_retained": proposed["negative_recall"] >= prior["negative_recall"],
        "positive_recall_gain_retained": proposed["positive_recall"] >= prior["positive_recall"],
        "accuracy_and_macro_f1_paired_improvement": all(
            paired["ci95"][measure] is not None and paired["ci95"][measure][0] > 0
            for measure in ("accuracy", "macro_f1")
        ),
        "other_modalities_predictions_unchanged": all(
            sum(change["changed"] for change in g["paired"][f"{candidate}_vs_old_guarded"]["transitions"].values()) == 0
            for condition, g in condition_groups.items() if condition != NO_TEXT
        ),
    }
    return {**criteria, "qualified": all(criteria.values())}


def load_speaker_policy(path):
    bundle = json.loads(path.read_bytes())
    if (bundle["version"] != speaker_temporal_guard.VERSION
            or bundle["code_sha256"] != digest(Path(speaker_temporal_guard.__file__))
            or bundle["fit_code_sha256"] != digest(FIT_CODE)
            or bundle["base_temporal_code_sha256"] != digest(Path(temporal_neutral_guard.__file__))
            or set(bundle["policies"]) != {"speaker_temporal"}):
        raise ValueError("Speaker policy differs from the locked calibration and inference code")
    selected = bundle["policies"]["speaker_temporal"]
    temporal_neutral_guard.validate_policy(selected)
    trial = selected["selected_cross_validated_trial"]
    if (selected["mode"] != "temporal" or type(selected["acoustic_neutral_veto"]) is not bool
            or selected["decision"] not in {"qualified_calibration", "exploratory_failed_calibration", "disabled_no_support"}
            or (selected["decision"] == "qualified_calibration") != bool(trial and trial["eligible"])):
        raise ValueError("Speaker policy has an invalid mode or external qualification")
    pinned = bundle["calibration_inputs_sha256"]
    verify_inputs(pinned, ())
    data_files = [Path(name) for name in pinned if Path(name).suffix == ".jsonl"]
    if len(data_files) != 2:
        raise ValueError("Speaker policy must pin both its baseline and speaker evidence")
    evidence_files = [item for item in data_files if "speaker_sync" in next(iter(rows(item)), {})]
    if len(evidence_files) != 1:
        raise ValueError("Could not identify the pinned speaker evidence file")
    evidence = evidence_files[0]
    baseline = next(item for item in data_files if item != evidence)
    receipt = evidence.parent / "identity.json"
    if str(receipt.resolve()) not in pinned:
        raise ValueError("Speaker policy is missing its calibration evidence receipt")
    provenance = json.loads(receipt.read_bytes())
    protocol = provenance["protocol"]
    verify_inputs(protocol["files"], (baseline, CAPTURE_CODE, SYNC_CODE))
    data = observations(baseline, evidence)
    if (provenance["id"] != json_hash(protocol) or protocol["version"] != CAPTURE_VERSION
            or protocol["method"] != CAPTURE_METHOD or protocol["transcript"] != "empty / no recognition"
            or len(data) != protocol["eligible_originals"]
            or any(probe["run_id"] != provenance["id"] for _, probe in data)):
        raise ValueError("Speaker policy calibration differs from its capture receipt")
    calibration_hashes = {old["sha256"] for old, _ in data}
    sources = {(old["dataset"], old["source"]) for old, _ in data}
    if (calibration_hashes != set(bundle["calibration_sha256"])
            or sources != set(map(tuple, bundle["calibration_sources"]))):
        raise ValueError("Expected source-independent CH-SIMS/CMMA speaker calibration")
    return selected, calibration_hashes, sources


def run(args):
    prior_bundle, prior_hashes, prior_sources = previous.read_policy(args.temporal_policy)
    policies = {"speaker_frozen": (prior_bundle["policies"]["temporal"], False)}
    if args.speaker_policy is not None:
        policy, speaker_hashes, speaker_sources = load_speaker_policy(args.speaker_policy)
        prior_hashes |= speaker_hashes
        prior_sources |= speaker_sources
        policies["speaker_calibrated"] = policy, policy["decision"] == "qualified_calibration"

    manifest, originals = read_roster(args.roster, prior_hashes)
    if prior_sources & {(row["dataset"], row["source"]) for row in originals.values()}:
        raise ValueError("MER2023 shares a source with calibration")
    baseline_receipt = args.baseline.parent / "identity.json"
    baseline_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    baseline = read_raw_baseline(args.baseline, manifest, baseline_id, profile)
    eligible = {key[:3] for key, row in baseline.items() if key[-1] == NO_TEXT
                and temporal_neutral_guard.is_eligible(row["unguarded"], row["guarded"])}

    prior_receipt = args.temporal_predictions.parent / "identity.json"
    prior_capture = previous.read_probe_receipt(prior_receipt, args.roster, args.baseline, len(eligible))
    old_probes = previous.read_probes(args.temporal_predictions, originals, eligible, prior_capture["id"])
    speaker_receipt = args.speaker_predictions.parent / "identity.json"
    speaker_capture = read_speaker_receipt(speaker_receipt, args.roster, args.baseline, args.temporal_predictions,
                                          len(originals), len(eligible))
    speaker_probes = previous.read_probes(args.speaker_predictions, originals, eligible, speaker_capture["id"])
    for key, probe in speaker_probes.items():
        validate_speaker_replacement(probe, old_probes[key], key)

    grouped = previous.evaluate(baseline, originals, old_probes, {"temporal": prior_bundle["policies"]["temporal"]})
    for condition, items in grouped.items():
        for item in items:
            item["prior_temporal"] = item.pop("temporal_guard")
            evidence = speaker_probes.get(identity(item)) if condition == NO_TEXT else None
            item["speaker_sync"] = evidence["speaker_sync"] if evidence is not None else None
            for name, (policy, _) in policies.items():
                item[name] = checked_review(condition, item, evidence, policy)

    files = [args.roster, args.baseline, baseline_receipt, args.temporal_predictions, prior_receipt,
             args.temporal_policy, args.speaker_predictions, speaker_receipt, Path(__file__),
             Path(speaker_temporal_guard.__file__)]
    if args.speaker_policy is not None:
        files.append(args.speaker_policy)
    groups = {condition: summarize(items, policies, args.bootstrap) for condition, items in grouped.items()}
    previous_errors = two_previous_neutral_errors(
        grouped[NO_TEXT], policies, old_probes, prior_bundle["policies"]["temporal"],
    )
    if len(previous_errors) != 2:
        raise ValueError("The locked prior experiment must reproduce the two known neutral regressions")
    report = {
        "dataset": "mer2023",
        "official_split": "Test1 (MER-MULTI)",
        "originals": EXPECTED_CLIPS,
        "n": len(baseline),
        "class_support": EXPECTED_SUPPORT,
        "label_rule": "valence < 0 negative; valence = 0 neutral; valence > 0 positive",
        "bootstrap_draws": args.bootstrap,
        "bootstrap_unit": "paired original clip; shared movie sources are unverified",
        "bootstrap_seed": SEED,
        "speaker_probe_id": speaker_capture["id"],
        "evidence_coverage": speaker_coverage(speaker_probes),
        "known_prior_neutral_errors": previous_errors,
        "inputs_sha256": {str(path.resolve()): digest(path) for path in files},
        "groups": groups,
        "acceptance": {name: acceptance(groups, name, qualified) for name, (_, qualified) in policies.items()},
    }
    write_atomic(args.predictions, (item for items in grouped.values() for item in items), lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(baseline)} original-condition pairs and {len(speaker_probes)} speaker probes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "baseline", "temporal-predictions", "temporal-policy", "speaker-predictions",
                 "predictions", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--speaker-policy", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if (args.bootstrap < 1 or args.predictions.resolve() == args.report.resolve()
            or any(path.exists() for path in (args.predictions, args.report))):
        parser.error("Choose two separate new outputs and a positive bootstrap size")
    run(args)


if __name__ == "__main__":
    main()
