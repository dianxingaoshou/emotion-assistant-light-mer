"""Compare the frozen no-text neutral review on all four MER2023 inputs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from emotion_assistant import no_text_neutral_review
from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts.benchmark_wemm_light_mer import json_hash
from scripts.capture_no_text_light_mer_evidence import SCHEMA, VIEWS, parity
from scripts.evaluate_mer2023_negative_guard import (
    EMPTY_TEXT_SHA256, EXPECTED_CLIPS, EXPECTED_SUPPORT, OUTPUT_LABELS, REPORT_MEASURES, STAGE2_SHA256,
    metrics, read_baseline_receipt, read_raw_baseline, read_roster, scores,
)
from scripts.evaluate_modal_contribution import CONDITIONS, MEDIA_ID, SEED, digest, identity, rows, write_atomic


NO_TEXT = "no_text"
ARMS = ("old_guarded", "no_text_neutral_review")
TRANSITIONS = ("changed", "corrected", "broken", "wrong_to_wrong")


def is_hash(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def read_policy(path):
    policy = json.loads(path.read_bytes())
    no_text_neutral_review.validate_policy(policy)
    if policy.get("code_sha256") != digest(Path(no_text_neutral_review.__file__)):
        raise ValueError("Neutral policy was locked with different review code")
    hashes, sources = policy.get("calibration_sha256"), policy.get("calibration_sources")
    if not isinstance(hashes, list) or not hashes or not all(is_hash(value) for value in hashes):
        raise ValueError("Policy must attest the original calibration media hashes")
    if (not isinstance(sources, list) or not sources
            or not all(isinstance(item, list) and len(item) == 2 and all(isinstance(x, str) and x for x in item)
                       for item in sources)):
        raise ValueError("Policy must attest the dataset and source pairs used for calibration")
    if any(dataset == "mer2023" for dataset, _ in sources):
        raise ValueError("MER2023 must stay outside policy calibration")
    pinned = policy.get("calibration_inputs_sha256")
    if not isinstance(pinned, dict) or not pinned:
        raise ValueError("Policy is missing the pinned calibration artifacts")
    declared_hashes, declared_sources = set(hashes), {tuple(item) for item in sources}
    found_hashes, found_sources = set(), set()
    for name, expected in pinned.items():
        path = Path(name)
        if digest(path) != expected:
            raise ValueError(f"Calibration artifact changed after policy lock: {path}")
        for row in rows(path):
            if row["condition"] != NO_TEXT:
                raise ValueError(f"Unexpected calibration input condition: {path}")
            found_hashes.add(row["sha256"])
            found_sources.add((row["dataset"], row["source"]))
    if found_hashes != declared_hashes or found_sources != declared_sources:
        raise ValueError("Calibration artifact identities differ from the policy")
    return policy, declared_hashes, declared_sources


def read_probe_receipt(path, roster, baseline):
    receipt = json.loads(path.read_bytes())
    settings = receipt["protocol"]
    files = settings["files"]
    if (receipt["id"] != json_hash(settings) or settings["artifact_schema"] != SCHEMA
            or settings["stage_sha256"] != STAGE2_SHA256
            or {name: frozenset(modes) for name, modes in settings["masks"].items()}
            != {name: frozenset(modes) for name, modes in VIEWS.items()}
            or settings["text"] != "zero transcript and no ASR in all three views"
            or Path(settings["roster_path"]).resolve() != roster.resolve()
            or Path(settings["archived_baseline"]).resolve() != baseline.resolve()
            or files.get(str(roster.resolve())) != digest(roster)
            or files.get(str(baseline.resolve())) != digest(baseline)):
        raise ValueError("No-text receipt does not match the frozen roster, baseline or modality protocol")
    for file, expected in files.items():
        if digest(Path(file)) != expected:
            raise ValueError(f"No-text evidence input changed since capture: {file}")
    return receipt["id"]


def check_prediction(view, allowed, context):
    label, observed, estimates = view.get("label"), view.get("used_modalities"), view.get("scores")
    if (not isinstance(observed, list) or len(set(observed)) != len(observed)
            or not set(observed) <= set(allowed)):
        raise ValueError(f"Withheld or repeated modality in {context}")
    if not observed:
        if view.get("status") != "insufficient_evidence" or label is not None or estimates is not None:
            raise ValueError(f"Prediction exists without evidence in {context}")
        return
    if (view.get("status") != "ok" or label not in LABELS or not isinstance(estimates, dict)
            or set(estimates) != set(LABELS)
            or any(type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1
                   for value in estimates.values())
            or not isclose(fsum(estimates.values()), 1.0, abs_tol=1e-6)
            or estimates[label] < max(estimates.values()) - 1e-8):
        raise ValueError(f"Invalid three-class scores in {context}")


def read_probes(path, original_rows, baseline, run_id):
    probes, max_delta = {}, 0.0
    for row in rows(path):
        key = identity(row)
        expected = original_rows.get(key)
        if (key in probes or expected is None or any(row[field] != expected[field] for field in MEDIA_ID)
                or row["condition"] != NO_TEXT or row.get("run_id") != run_id
                or row.get("transcript_sha256") != EMPTY_TEXT_SHA256):
            raise ValueError(f"Probe disagrees with the locked no-text original or transcript: {key}")
        for name, observed in VIEWS.items():
            check_prediction(row[name], observed, f"{key} / {name}")
        comparison = parity(row["av"], baseline[(*key, NO_TEXT)]["light"])
        if not comparison["equal"] or comparison != row["archived_av_parity"]:
            raise ValueError(f"Fresh audio+visual evidence differs from the archived Stage 2 prediction: {key}")
        max_delta = max(max_delta, comparison["max_score_delta"])
        probes[key] = row
    if probes.keys() != original_rows.keys():
        raise ValueError("Fresh audio and visual probes must cover the full set of 411 originals")
    return probes, max_delta


def evaluate(baseline, originals, probes, policy):
    grouped = {condition: [] for condition in CONDITIONS}
    for key, record in baseline.items():
        condition = key[-1]
        prior = record["guarded"]
        evidence = probes[key[:3]] if condition == NO_TEXT else None
        revised = no_text_neutral_review.review_prediction(condition, prior, evidence, policy)
        if revised["label"] != prior["label"]:
            if condition != NO_TEXT or prior["label"] not in {"negative", "positive"} or revised["label"] != "neutral":
                raise ValueError(f"Reviewer changed a protected decision: {key}")
            check_prediction({**revised, "status": "ok", "used_modalities": prior["used_modalities"]},
                             CONDITIONS[condition], key)
        elif revised["scores"] != prior["scores"]:
            raise ValueError(f"Reviewer changed scores without issuing a neutral rescue: {key}")
        grouped[condition].append({
            **{field: record[field] for field in MEDIA_ID}, "condition": condition,
            "valence": originals[key[:3]]["valence"], "old_guarded": prior, "no_text_neutral_review": revised,
            "light_mer_only": record["light"], "evidence": {name: evidence[name] for name in VIEWS} if evidence else None,
        })
    return grouped


def summarize(items, draws):
    if len(items) != EXPECTED_CLIPS:
        raise ValueError("Each condition must include all 411 originals")
    matrix = np.zeros((EXPECTED_CLIPS, len(ARMS), len(LABELS), len(OUTPUT_LABELS)), dtype=np.int64)
    changes, gains = ({name: Counter() for name in LABELS} for _ in range(2))
    reasons = Counter()
    for i, record in enumerate(items):
        truth = record["truth"]
        old, new = (record[arm]["label"] for arm in ARMS)
        standalone = record["light_mer_only"]["label"]
        for j, label in enumerate((old, new)):
            matrix[i, j, LABELS.index(truth), LABELS.index(label) if label in LABELS else -1] += 1
        if old != new:
            changes[truth]["changed"] += 1
            changes[truth]["corrected"] += new == truth
            changes[truth]["broken"] += old == truth
            changes[truth]["wrong_to_wrong"] += old != truth and new != truth
        if old == truth and standalone != truth:
            gains[truth]["old_correct_gains"] += 1
            gains[truth]["retained" if new == truth else "lost"] += 1
        reasons[record["no_text_neutral_review"]["reason"]] += 1
    observed = matrix.sum(axis=0)
    estimates = metrics(observed)
    weights = np.random.default_rng(SEED).multinomial(EXPECTED_CLIPS, np.full(EXPECTED_CLIPS, 1 / EXPECTED_CLIPS), size=draws)
    sampled = metrics((weights @ matrix.reshape(EXPECTED_CLIPS, -1)).reshape(draws, *observed.shape))
    delta = sampled[:, 1] - sampled[:, 0]
    intervals = {
        name: np.quantile(column[np.isfinite(column)], [.025, .975]).tolist() if np.isfinite(column).any() else None
        for name, column in zip(REPORT_MEASURES, delta.T, strict=True)
    }
    arms = {}
    for i, name in enumerate(ARMS):
        arms[name] = {**scores(estimates[i]), "confusion": {
            label: dict(zip(OUTPUT_LABELS, observed[i, j].tolist(), strict=True)) for j, label in enumerate(LABELS)
        }}
    return {
        "n": len(items), "class_support": EXPECTED_SUPPORT, "arms": arms,
        "paired_vs_old_guarded": {"delta": scores(estimates[1] - estimates[0]), "ci95": intervals, "transitions": {
            label: {name: changes[label][name] for name in TRANSITIONS} for label in LABELS
        }},
        "retention_of_old_correct_gains_vs_light_mer": {
            label: {name: gains[label][name] for name in ("old_correct_gains", "retained", "lost")} for label in LABELS
        },
        "review_reasons": dict(reasons),
    }


def run(args):
    policy, development_hashes, development_sources = read_policy(args.policy)
    manifest, originals = read_roster(args.roster, development_hashes)
    if development_sources & {(row["dataset"], row["source"]) for row in originals.values()}:
        raise ValueError("Evaluation sources overlap with policy calibration sources")
    baseline_receipt = args.baseline.parent / "identity.json"
    baseline_id, profile = read_baseline_receipt(baseline_receipt, args.roster)
    baseline = read_raw_baseline(args.baseline, manifest, baseline_id, profile)
    probes_receipt = args.probes.parent / "identity.json"
    probe_id = read_probe_receipt(probes_receipt, args.roster, args.baseline)
    probes, max_delta = read_probes(args.probes, originals, baseline, probe_id)
    grouped = evaluate(baseline, originals, probes, policy)
    inputs = (args.roster, args.baseline, baseline_receipt, args.probes, probes_receipt, args.policy)
    report = {
        "dataset": "mer2023", "official_split": "Test1 (MER-MULTI)",
        "originals": len(originals), "n": len(baseline), "class_support": EXPECTED_SUPPORT,
        "label_rule": "valence < 0 negative; valence = 0 neutral; valence > 0 positive",
        "bootstrap_draws": args.bootstrap, "bootstrap_unit": "paired original clip; shared movie sources are unverified",
        "policy_sha256": digest(args.policy), "review_code_sha256": policy["code_sha256"],
        "fresh_no_text_probe_id": probe_id, "fresh_no_text_av_parity": {"matched": len(probes), "max_score_delta": max_delta},
        "inputs_sha256": {str(path.resolve()): digest(path) for path in inputs},
        "groups": {condition: summarize(items, args.bootstrap) for condition, items in grouped.items()},
    }
    write_atomic(args.predictions, (row for items in grouped.values() for row in items), lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(baseline)} paired original-condition rows with {len(probes)} fresh no-text probes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "baseline", "probes", "policy", "predictions", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if (args.bootstrap < 1 or args.predictions.resolve() == args.report.resolve()
            or any(path.exists() for path in (args.predictions, args.report))):
        parser.error("Choose two separate new outputs and a positive bootstrap size")
    run(args)


if __name__ == "__main__":
    main()
