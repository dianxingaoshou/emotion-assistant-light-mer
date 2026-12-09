"""Evaluate the frozen negative guard on all 411 MER2023 Test1 valence clips."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

import numpy as np

from emotion_assistant import negative_stance_guard, stance_review
from emotion_assistant.light_mer_legacy_fusion import LABELS, combine, protect_neutral
from scripts import evaluate_stance_review
from scripts.benchmark_wemm_light_mer import json_hash
from scripts.capture_light_mer_modal_contribution import original_reference, text_hash
from scripts.evaluate_modal_contribution import CONDITIONS, MEDIA_ID, MEASURES, SEED, _finite, _values, digest, identity, load_baseline, rows, write_atomic
from scripts.evaluate_negative_stance_guard import checked_capture, evaluate, read_probe, receipt_for


EXPECTED_SUPPORT = {"negative": 255, "neutral": 40, "positive": 116}
EXPECTED_CLIPS = sum(EXPECTED_SUPPORT.values())
ARMS = ("old_guarded", "negative_guard")
OUTPUT_LABELS = (*LABELS, "no_prediction")
REPORT_MEASURES = (*MEASURES, "negative_recall")
NO_AUDIO = "no_audio"
EMPTY_TEXT_SHA256 = text_hash("")
POLICY_SHA256 = "ce7d6149f6101e7ca076c1a5d08b7f7227373146e416e27e6a72a6e6c4954f59"
NEGATIVE_GUARD_SHA256 = "57e047cfce393d256c15b588bdbb1a720878befa4bc451ff848b760b9f807801"
STAGE2_SHA256 = "cc08dc7218ba6674a406f72fb6d97f12f6430046c391648acb56d8d55e429ed7"
FUSION_PROFILE_SHA256 = "cbe4df5e7b61a8a82daa54c023ff2a4a9666583530a093f737cf2be7c0cba93b"
BASELINE_ARTIFACTS = {
    "head.json": "7be9ad1b792b23df3950383236539ca855fde39a9d1376c8eb42f5e16cb7efa5",
    "profile.json": FUSION_PROFILE_SHA256,
    "fusion-heads.json": "628afc297f1cf58a47a849e24726a8f69737a65e42e31f877b6ddc2d691fe89f",
    "verified-model.json": "045872f0569406c1e51fabe1e403b94ee36b69a41a7af97497149244ce6f83b8",
    "light_mer_legacy_fusion.py": "de31d30b9a07fef7331b6d73b535a30b559f65c591de84157939d4d371f99c4c",
}


def read_roster(path, development_media):
    manifest = {}
    originals = {}
    for row in rows(path):
        key = (*identity(row), row["condition"])
        if key[:2] != ("mer2023", "test") or key in manifest or key[-1] not in CONDITIONS:
            raise ValueError(f"Unexpected or duplicate Test1 roster row: {key}")
        valence = row["valence"]
        if type(valence) not in (int, float) or not isfinite(valence):
            raise ValueError(f"Missing or invalid Test1 valence: {key}")
        expected = "negative" if valence < 0 else "positive" if valence > 0 else "neutral"
        if row["truth"] != expected or (key[-1] != NO_AUDIO and original_reference(row)):
            raise ValueError(f"Invalid valence sign label or transcript scope: {key}")
        prior = originals.setdefault(key[:3], row)
        if any(row[field] != prior[field] for field in (*MEDIA_ID, "valence", "media")):
            raise ValueError(f"Four conditions do not refer to one original: {key}")
        manifest[key] = row

    counts = Counter(row["truth"] for row in originals.values())
    if counts != EXPECTED_SUPPORT or manifest.keys() != {
        (*clip, condition) for clip in originals for condition in CONDITIONS
    }:
        raise ValueError(f"Expected all 411 Test1 originals and four inputs per original, found {dict(counts)}")
    hashes = {row["sha256"] for row in originals.values()}
    if len(hashes) != EXPECTED_CLIPS or hashes & development_media:
        raise ValueError("Roster repeats an original or shares an exact original with policy development")
    for row in originals.values():
        if digest(Path(row["media"])) != row["sha256"]:
            raise ValueError(f"Original media changed since roster lock: {identity(row)}")
    return manifest, originals


def read_baseline_receipt(path, roster):
    receipt = json.loads(path.read_bytes())
    protocol = receipt["protocol"]
    files, baseline_files = protocol["files"], protocol["baseline_files"]
    if (receipt["id"] != json_hash(protocol) or protocol["artifact_schema"] != "mer2023-guarded-one-per-clip-v1"
            or Path(protocol["roster_path"]).resolve() != roster.resolve()
            or files.get(str(roster.resolve())) != digest(roster)
            or protocol["stage_sha256"] != STAGE2_SHA256
            or {name: frozenset(modes) for name, modes in protocol["masks"].items()} != CONDITIONS):
        raise ValueError("MER2023 baseline receipt does not match the frozen four-condition roster and Stage 2 model")
    fusion_path = None
    for name, expected in BASELINE_ARTIFACTS.items():
        matched = [Path(entry) for entry, sha in baseline_files.items() if Path(entry).name == name and sha == expected]
        if len(matched) != 1:
            raise ValueError(f"Frozen comparison baseline artifact missing from receipt: {name}")
        if name == "profile.json":
            fusion_path = matched[0]
    for file, expected in (files | baseline_files).items():
        if digest(Path(file)) != expected:
            raise ValueError(f"Baseline artifact changed after capture: {file}")
    return receipt["id"], json.loads(fusion_path.read_bytes())["hybrid"]


def read_raw_baseline(path, manifest, run_id, profile):
    baseline = load_baseline(path)
    if baseline.keys() != manifest.keys():
        raise ValueError("Raw baseline does not cover the locked 1644 original-condition pairs exactly")
    for key, row in baseline.items():
        expected = manifest[key]
        condition = row["condition"]
        if (any(row[field] != expected[field] for field in MEDIA_ID) or row.get("run_id") != run_id
                or row.get("baseline_source") != "raw_recomputed_joint"):
            raise ValueError(f"Baseline does not attest the locked original and raw run: {key}")
        reference_sha = text_hash(original_reference(expected))
        if row.get("reference_sha256") != reference_sha:
            raise ValueError(f"Baseline reference differs from the matched transcript: {key}")
        if condition in (NO_AUDIO, "no_text") and row.get("transcript_sha256") != reference_sha:
            raise ValueError(f"Baseline saw unexpected text: {key}")
        for arm in ("light", "head", "legacy", "unguarded", "guarded"):
            result = row[arm]
            if not set(result.get("used_modalities", ())) <= CONDITIONS[condition]:
                raise ValueError(f"Withheld modality reached {arm}: {key}")
            if condition == NO_AUDIO and reference_sha == EMPTY_TEXT_SHA256 and "text" in result.get("used_modalities", ()):
                raise ValueError(f"No-audio baseline read a transcript absent from the fixed package: {key}")
        mixed = combine(row["head"], row["legacy"], condition, profile)
        guarded = protect_neutral(mixed, row["light"], row["head"], .5)
        if mixed != row["unguarded"] or guarded != row["guarded"]:
            raise ValueError(f"Baseline differs from the frozen teacher-plus-neutral-guard formula: {key}")
    return baseline


def read_semantics(path, roster, manifest, originals):
    run_id, plan = checked_capture(path)
    if (evaluate_stance_review.verify_capture(path) != run_id
            or plan["files"].get(str(roster.resolve())) != digest(roster)):
        raise ValueError("Stance capture does not match the frozen model, code, and Test1 roster")
    result = {}
    for row in rows(path):
        key = identity(row)
        fixed = manifest.get((*key, NO_AUDIO))
        if (key in result or fixed is None or row.get("condition") != NO_AUDIO or row.get("run_id") != run_id
                or any(row[field] != fixed[field] for field in MEDIA_ID)
                or row.get("reference_sha256") != text_hash(original_reference(fixed))):
            raise ValueError(f"Stance analysis refers to a different original or fixed transcript: {key}")
        if not isinstance(row["semantics"], dict) or row["semantics"].get("status") not in {
            "ok", "invalid_response", "service_error", "no_usable_text",
        }:
            raise ValueError(f"Undocumented stance response status: {key}")
        result[key] = row
    if result.keys() != originals.keys():
        raise ValueError("Stance analysis must account for all 411 original clips")
    return result


def metrics(counts):
    negative = counts[..., 0, 0]
    negative_n = counts[..., 0, :].sum(axis=-1)
    recall = np.divide(negative, negative_n, out=np.full(negative.shape, np.nan), where=negative_n > 0)
    return np.concatenate((_values(counts), recall[..., None]), axis=-1)


def scores(values):
    return dict(zip(REPORT_MEASURES, map(_finite, values), strict=True))


def summarize(observations, draws):
    if len(observations) != EXPECTED_CLIPS or len({identity(row) for row in observations}) != EXPECTED_CLIPS:
        raise ValueError("Per-condition comparison must contain one row per original clip")
    counts = np.zeros((EXPECTED_CLIPS, len(ARMS), len(LABELS), len(OUTPUT_LABELS)), dtype=np.int64)
    changes = {label: Counter() for label in LABELS}
    protected_harm = Counter()
    reasons, probes, semantics_status = Counter(), Counter(), Counter()
    for i, row in enumerate(observations):
        truth = row["truth"]
        before, after = (row[arm]["label"] for arm in ARMS)
        for j, label in enumerate((before, after)):
            counts[i, j, LABELS.index(truth), OUTPUT_LABELS.index(label) if label in LABELS else -1] += 1
        if before != after:
            changes[truth]["changed"] += 1
            changes[truth]["corrected"] += after == truth
            changes[truth]["broken"] += before == truth
            changes[truth]["wrong_to_wrong"] += before != truth and after != truth
        if before == "negative" and row["stance_review"]["label"] == "neutral" and after == "negative":
            protected_harm[truth] += 1
        reasons[row["negative_guard"]["reason"]] += 1
        if row["negative_evidence"] is not None:
            probe = row["negative_evidence"]
            probes[probe.get("verdict", probe["status"])] += 1
            semantics_status[row["semantics"]["status"]] += 1
    observed = counts.sum(axis=0)
    estimates = metrics(observed)
    weights = np.random.default_rng(SEED).multinomial(EXPECTED_CLIPS, np.full(EXPECTED_CLIPS, 1 / EXPECTED_CLIPS), size=draws)
    bootstrap = (weights @ counts.reshape(EXPECTED_CLIPS, -1)).reshape(draws, *observed.shape)
    boot_values = metrics(bootstrap)
    delta = boot_values[:, 1] - boot_values[:, 0]
    intervals = {name: np.quantile(column[np.isfinite(column)], [.025, .975]).tolist()
                 if np.isfinite(column).any() else None for name, column in zip(REPORT_MEASURES, delta.T, strict=True)}
    arms = {}
    for i, arm in enumerate(ARMS):
        arms[arm] = {**scores(estimates[i]),
                     "confusion": {label: dict(zip(OUTPUT_LABELS, observed[i, j].tolist(), strict=True))
                                   for j, label in enumerate(LABELS)}}
    return {"n": len(observations), "class_support": EXPECTED_SUPPORT, "arms": arms,
            "paired_vs_old_guarded": {"delta": scores(estimates[1] - estimates[0]), "ci95": intervals,
                                      "transitions": {truth: {name: changes[truth][name]
                                                              for name in ("changed", "corrected", "broken", "wrong_to_wrong")}
                                                      for truth in LABELS}},
            "vetoed_stance_only_negative_to_neutral_by_truth": {truth: protected_harm[truth] for truth in LABELS},
            "review_reasons": dict(reasons), "probe_verdicts": dict(probes), "semantics_status": dict(semantics_status)}


def run(args):
    policy, _, development_media = evaluate_stance_review.check_policy(
        args.policy, digest(Path(stance_review.__file__)), digest(Path(evaluate_stance_review.__file__)),
    )
    if (digest(args.policy) != POLICY_SHA256 or digest(Path(negative_stance_guard.__file__)) != NEGATIVE_GUARD_SHA256
            or negative_stance_guard.VERSION != "negative-stance-evidence-v2"):
        raise ValueError("The prior stance policy or negative guard changed before the MER2023 holdout")
    manifest, originals = read_roster(args.roster, development_media)
    baseline_receipt = args.baseline_receipt or args.baseline.parent / "identity.json"
    run_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    baseline = read_raw_baseline(args.baseline, manifest, run_id, profile)
    semantics = read_semantics(args.semantics, args.roster, manifest, originals)
    evidence = read_probe(args.negative_evidence, semantics)
    expected_empty = {key for key, row in semantics.items() if row["reference_sha256"] == EMPTY_TEXT_SHA256}
    for key in expected_empty:
        if semantics[key]["semantics"]["status"] != "no_usable_text" or evidence[key]["status"] != "no_usable_text":
            raise ValueError(f"An empty fixed transcript produced usable text evidence: {key}")
    witness = evaluate_stance_review.read_witness(args.witness, semantics)
    predictions = evaluate(baseline, semantics, evidence, policy, witness)
    by_condition = {name: [] for name in CONDITIONS}
    for item in predictions:
        key = identity(item)
        item["valence"] = originals[key]["valence"]
        before, after = (item[arm]["label"] for arm in ARMS)
        if before != after and (item["condition"] != NO_AUDIO or key in expected_empty
                                or (before, after) != ("negative", "neutral")):
            raise ValueError(f"The negative guard changed a protected or unsupported decision: {key}")
        by_condition[item["condition"]].append(item)
    paths = [args.roster, args.baseline, baseline_receipt, args.semantics, receipt_for(args.semantics),
             args.negative_evidence, receipt_for(args.negative_evidence), args.policy]
    if args.witness is not None:
        paths.append(args.witness)
    report = {"dataset": "mer2023", "official_split": "Test1 (MER-MULTI)", "n": len(predictions),
              "originals": EXPECTED_CLIPS, "class_support": EXPECTED_SUPPORT, "masked_transcripts_missing": len(expected_empty),
              "label_rule": "valence < 0 negative; valence = 0 neutral; valence > 0 positive",
              "bootstrap_draws": args.bootstrap, "bootstrap_unit": "paired original clip; shared movie sources are unverified",
              "policy_sha256": POLICY_SHA256, "negative_guard_sha256": NEGATIVE_GUARD_SHA256,
              "evaluator_sha256": digest(Path(__file__)),
              "inputs_sha256": {str(path.resolve()): digest(path) for path in paths},
              "groups": {condition: summarize(items, args.bootstrap) for condition, items in by_condition.items()}}
    write_atomic(args.predictions, predictions, lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(predictions)} paired rows from {EXPECTED_CLIPS} MER2023 Test1 originals.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-receipt", type=Path)
    parser.add_argument("--semantics", type=Path, required=True)
    parser.add_argument("--negative-evidence", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--witness", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    outputs = {args.predictions.resolve(), args.report.resolve()}
    if len(outputs) != 2 or any(path.exists() for path in outputs) or args.bootstrap <= 0:
        parser.error("Choose two new output paths and a positive bootstrap size")
    run(args)


if __name__ == "__main__":
    main()
