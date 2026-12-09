"""Fit a neutral stance revision on CMMA development, then evaluate frozen raw cohorts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path

import numpy as np

from emotion_assistant import stance_review
from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts.benchmark_wemm_light_mer import json_hash
from scripts.evaluate_modal_contribution import (
    CONDITIONS, MEDIA_ID, MEASURES, _finite, _values, digest, identity, load_baseline, rows, write_atomic,
)
from scripts.evaluate_no_audio_disagreement_review import EMPTY_TEXT_SHA256, NO_AUDIO
from scripts.evaluate_text_visual_repair import _bootstrap_counts, _paired_summary


VERSION = "stance-neutral-review-v1"
BONUSES = (0.0, 0.5, 1.0, 1.5, 2.0)
ARMS = ("old_guarded", "stance_review")
DEV_SPLITS = frozenset(("dev", "valid", "development", "validation"))
SEMANTIC_FIELDS = ("status", "event", "stance", "kind", "event_quote", "stance_quote")


def source_key(row):
    return row["dataset"], row["source"]


def provenance(records):
    return {source_key(row) for row in records}, {row["sha256"] for row in records}


def verify_capture(semantics_path):
    path = semantics_path.with_suffix(semantics_path.suffix + ".identity.json")
    if not path.exists():
        return None
    receipt = json.loads(path.read_bytes())
    plan = receipt["plan"]
    code = Path(stance_review.__file__).resolve()
    if (receipt["run_id"] != json_hash(plan) or plan["version"] != VERSION or plan["model"] != stance_review.MODEL
            or plan["digest"] != stance_review.MODEL_DIGEST or plan["files"].get(str(code)) != digest(code)):
        raise ValueError("Transcript judgments were captured with a different stance policy implementation or checkpoint")
    return receipt["run_id"]


def read_inputs(baseline_paths, semantics_path, phase, forbidden_sources=(), forbidden_media=()):
    conditions = CONDITIONS.keys() if phase == "confirm" else {NO_AUDIO}
    datasets = {"cmma", "chsims"} if phase == "confirm" else {"cmma"}
    splits = DEV_SPLITS if phase == "fit" else {"test"}
    baseline = {}
    for path in baseline_paths:
        for key, row in load_baseline(path).items():
            if row["condition"] not in conditions or (phase == "fit" and row["dataset"] != "cmma"):
                continue
            if row["dataset"] not in datasets or row["split"] not in splits or key in baseline:
                raise ValueError(f"Unexpected or duplicate {phase} baseline row: {key}")
            baseline[key] = row

    run_id = verify_capture(semantics_path)
    semantics = {}
    original_hashes = set()
    for row in rows(semantics_path):
        key = identity(row)
        if phase == "fit" and row["dataset"] != "cmma":
            continue
        if row["dataset"] not in datasets or row["split"] not in splits or row.get("condition", NO_AUDIO) != NO_AUDIO:
            raise ValueError(f"Unexpected {phase} transcript analysis: {key}")
        if run_id is not None and row.get("run_id") != run_id:
            raise ValueError(f"Transcript analysis differs from its capture receipt: {key}")
        if key in semantics or row["sha256"] in original_hashes:
            raise ValueError(f"Repeated original in {phase} transcript analysis: {key}")
        if source_key(row) in forbidden_sources or row["sha256"] in forbidden_media:
            raise ValueError(f"Evaluation reuses a development or screen original or source: {key}")
        original = baseline.get((*key, NO_AUDIO))
        if original is None or any(row[name] != original[name] for name in MEDIA_ID):
            raise ValueError(f"Baseline and transcript analysis refer to different originals: {key}")
        fingerprint = row["reference_sha256"]
        if (not isinstance(fingerprint, str) or len(fingerprint) != 64 or fingerprint == EMPTY_TEXT_SHA256
                or original.get("reference_sha256") != fingerprint
                or ((phase != "fit" or original.get("transcript_sha256") is not None)
                    and original.get("transcript_sha256") != fingerprint)):
            raise ValueError(f"The fixed no-audio transcript differs from the baseline: {key}")
        if not isinstance(row["semantics"], dict) or "status" not in row["semantics"]:
            raise ValueError(f"Expected one structured transcript analysis with a status: {key}")
        semantics[key] = row
        original_hashes.add(row["sha256"])

    expected_keys = {(*key, condition) for key in semantics for condition in conditions}
    if not expected_keys or baseline.keys() != expected_keys or {key[0] for key in semantics} != datasets:
        raise ValueError(f"{phase} must exactly cover the named original cohort and input conditions")
    for key, old in baseline.items():
        item = semantics[key[:3]]
        if any(old[field] != item[field] for field in MEDIA_ID):
            raise ValueError(f"Four conditions do not refer to the same original: {key}")
    return baseline, semantics


def read_witness(path, semantics):
    if path is None:
        return {}
    witness = {}
    seen = set()
    for row in rows(path):
        key = identity(row)
        item = semantics.get(key)
        if (key in seen or item is None or row.get("condition") != NO_AUDIO
                or any(row[field] != item[field] for field in MEDIA_ID)
                or row.get("transcript_sha256") != item["reference_sha256"]):
            raise ValueError(f"Speaker witness must identify the same audio-masked original and transcript: {key}")
        seen.add(key)
        confirmed = row.get("speaker_confirmed")
        status = row.get("speaker_status")
        if type(confirmed) is not bool or confirmed != (status == "verified_target_speaker"):
            raise ValueError(f"Speaker witness status is inconsistent: {key}")
        if not confirmed:
            if row.get("label") is not None or row.get("visual") is not None:
                raise ValueError(f"Unverified speaker carried visual evidence: {key}")
            continue
        source, matched, quality, label = (row.get(name) for name in
                                           ("verification_source", "matched_frames", "visual_quality", "label"))
        if (not isinstance(source, str) or not source.strip() or type(matched) is not int or matched < 3
                or type(quality) not in (int, float) or not isfinite(quality) or not 0 < quality <= 1
                or label not in (*LABELS, None) or not row.get("visual")):
            raise ValueError(f"Verified face witness lacks documented speaker or visual evidence: {key}")
        witness[key] = {name: row[name] for name in ("speaker_confirmed", "speaker_status", "label")}
    if seen != semantics.keys():
        raise ValueError("The speaker witness is incomplete for the frozen cohort")
    return witness


def evaluate(baseline, semantics, policy, witness=None):
    witness = witness or {}
    output = []
    for key, row in baseline.items():
        condition = row["condition"]
        item = semantics[key[:3]]
        fixed = {field: item["semantics"].get(field) for field in SEMANTIC_FIELDS} if condition == NO_AUDIO else None
        visual = witness.get(key[:3]) if condition == NO_AUDIO else None
        old = row["guarded"]
        revision = stance_review.review_prediction(condition, old, fixed, policy, visual=visual)
        can_revise = condition == NO_AUDIO and old["label"] == "negative"
        if revision["label"] != old["label"] and (not can_revise or revision["label"] != "neutral"):
            raise ValueError(f"Revision changed a protected decision: {key}")
        if ((not can_revise and revision["scores"] != old["scores"]) or not revision["reason"]
                or (revision.get("visual_used") and (not visual or visual["label"] not in LABELS))):
            raise ValueError(f"Invalid score or review status: {key}")
        old_neutral = old["scores"].get("neutral") if isinstance(old["scores"], dict) else None
        revised_neutral = revision["scores"].get("neutral") if isinstance(revision["scores"], dict) else None
        if (fixed and fixed["stance"] == "neutral" and type(old_neutral) in (int, float)
                and (type(revised_neutral) not in (int, float) or revised_neutral < old_neutral - 1e-10)):
            raise ValueError(f"Neutral stance decreased the old neutral score: {key}")
        output.append({**{field: row[field] for field in MEDIA_ID}, "condition": condition,
                       "old_guarded": old, "stance_review": revision, "semantics": fixed,
                       "verified_speaker": visual is not None,
                       "reference_sha256": item["reference_sha256"] if fixed is not None else None,
                       "baseline_source": row.get("baseline_source")})
    return output


def summarize(observations, draws=0):
    grouped = defaultdict(list)
    for row in observations:
        grouped[source_key(row)].append(row)
    labels = (*LABELS, "no_prediction")
    counts = np.zeros((len(grouped), len(ARMS), len(LABELS), len(labels)), dtype=np.int64)
    switches = {label: Counter() for label in LABELS}
    reasons, semantics_status = Counter(), Counter()
    for source_index, originals in enumerate(grouped.values()):
        for row in originals:
            truth = row["truth"]
            old, new = (row[arm]["label"] for arm in ARMS)
            for i, label in enumerate((old, new)):
                counts[source_index, i, LABELS.index(truth), labels.index(label) if label in labels else -1] += 1
            reasons[row["stance_review"]["reason"]] += 1
            if row["semantics"] is not None:
                semantics_status[row["semantics"]["status"]] += 1
            if old != new:
                switches[truth]["changed"] += 1
                switches[truth]["corrected"] += new == truth
                switches[truth]["broken"] += old == truth
                switches[truth]["wrong_to_wrong"] += old != truth and new != truth
    total = counts.sum(axis=0)
    scores = _values(total)
    samples = _bootstrap_counts(counts, list(grouped), draws) if draws else None
    arms = {}
    for i, arm in enumerate(ARMS):
        arms[arm] = dict(zip(MEASURES, map(_finite, scores[i]), strict=True))
        arms[arm]["confusion"] = {label: dict(zip(labels, total[i, j].tolist(), strict=True))
                                  for j, label in enumerate(LABELS)}
    candidate = arms["stance_review"]
    candidate["paired_vs_old_guarded"] = {**_paired_summary(scores, samples, (0, 1)),
        "transitions": {truth: {kind: counter[kind] for kind in ("changed", "corrected", "broken", "wrong_to_wrong")}
                        for truth, counter in switches.items()}}
    candidate["reasons"] = dict(reasons)
    candidate["semantics_status"] = dict(semantics_status)
    candidate["visual_evidence"] = {"certified": sum(row["verified_speaker"] for row in observations),
                                    "consumed": sum(bool(row["stance_review"].get("visual_used")) for row in observations)}
    worst = None
    if len(grouped) > 1:
        leave_one = _values(total - counts)
        worst = {metric: float(np.min(leave_one[:, 1, i] - leave_one[:, 0, i]))
                 for i, metric in enumerate(MEASURES[:2])}
    return {"n": len(observations), "sources": len(grouped), "arms": arms,
            "changed_sources": sum(any(row["old_guarded"]["label"] != row["stance_review"]["label"] for row in items)
                                   for items in grouped.values()),
            "worst_leave_one_source_out_delta": worst}


def fit_policy(baseline, semantics):
    if {item["truth"] for item in semantics.values()} != set(LABELS):
        raise ValueError("The CMMA development cohort must cover all three labels")
    candidates = []
    for bonus in BONUSES:
        policy = {"version": VERSION, "neutral_log_odds_bonus": bonus}
        results = summarize(evaluate(baseline, semantics, policy))
        delta = results["arms"]["stance_review"]["paired_vs_old_guarded"]["delta"]
        worst = results["worst_leave_one_source_out_delta"]
        eligible = (delta["accuracy"] > 0 and delta["macro_f1"] > 0 and delta["positive_recall"] == 0
                    and delta["neutral_recall"] > 0 and worst is not None
                    and min(worst.values()) >= -1e-12)
        candidates.append({"rule": policy, "eligible": eligible, "delta": delta, **results})

    def rank(candidate):
        delta = candidate["delta"]
        return (delta["macro_f1"], delta["accuracy"], delta["neutral_recall"], -candidate["rule"]["neutral_log_odds_bonus"])

    passed = [row for row in candidates if row["eligible"]]
    active = [row for row in candidates if row["changed_sources"]]
    if passed:
        return max(passed, key=rank), candidates, "passed_development"
    if active:
        return max(active, key=rank), candidates, "exploratory_failed_development"
    return candidates[0], candidates, "disabled_no_revisions"


def lock_policy(args, review_hash, evaluator_hash):
    baseline, semantics = read_inputs(args.baseline, args.semantics, "fit")
    choice, candidates, decision = fit_policy(baseline, semantics)
    sources, media = provenance(list(semantics.values()))
    result = {**choice["rule"], "decision": decision, "deployment_eligible_development": choice["eligible"],
              "development_sources": sorted(sources), "development_sha256": sorted(media),
              "code_sha256": review_hash, "evaluator_sha256": evaluator_hash,
              "inputs_sha256": {str(path.resolve()): digest(path) for path in (*args.baseline, args.semantics)},
              "selected_development": choice, "candidates": candidates}
    write_atomic(args.policy, result)
    print(json.dumps({key: result[key] for key in ("decision", "neutral_log_odds_bonus", "selected_development")},
                     ensure_ascii=False), flush=True)


def check_policy(path, review_hash, evaluator_hash):
    policy = json.loads(path.read_bytes())
    if (policy["version"] != VERSION or policy["neutral_log_odds_bonus"] not in BONUSES
            or policy["code_sha256"] != review_hash or policy["evaluator_sha256"] != evaluator_hash):
        raise ValueError("Stance review or evaluation code changed after the development lock")
    sources = {tuple(pair) for pair in policy["development_sources"]}
    media = set(policy["development_sha256"])
    if not sources or {source[0] for source in sources} != {"cmma"} or not media:
        raise ValueError("A locked policy must identify all CMMA development sources and originals")
    return policy, sources, media


def check_screen(path, policy_hash, development_sources, development_media):
    screen = rows(path)
    if (not screen or len({identity(row) for row in screen}) != len(screen)
            or any(row.get("phase") != "screen" or row.get("policy_sha256") != policy_hash
                   or row["dataset"] != "cmma" or row["split"] != "test" or row["condition"] != NO_AUDIO for row in screen)):
        raise ValueError("Confirmation requires an independent CMMA screen with the same locked policy")
    screen_sources, screen_media = provenance(screen)
    if (len(screen_media) != len(screen) or screen_sources & development_sources or screen_media & development_media):
        raise ValueError("CMMA screen reuses development data or repeats an original")
    return screen_sources, screen_media


def evaluate_phase(args, review_hash, evaluator_hash):
    policy, blocked_sources, blocked_media = check_policy(args.policy, review_hash, evaluator_hash)
    policy_hash = digest(args.policy)
    screen_hash = None
    if args.phase == "confirm":
        screen_sources, screen_media = check_screen(args.screen_predictions, policy_hash, blocked_sources, blocked_media)
        blocked_sources |= screen_sources
        blocked_media |= screen_media
        screen_hash = digest(args.screen_predictions)
    baseline, semantics = read_inputs(args.baseline, args.semantics, args.phase, blocked_sources, blocked_media)
    witness = read_witness(args.witness, semantics)
    results = evaluate(baseline, semantics, policy, witness)
    groups = defaultdict(list)
    for row in results:
        row.update(phase=args.phase, policy_sha256=policy_hash)
        dataset, condition = row["dataset"], row["condition"]
        for key in ("all", f"condition/{condition}", f"dataset/{dataset}", f"dataset/{dataset}/{condition}"):
            groups[key].append(row)
    inputs = [*args.baseline, args.semantics]
    if args.witness is not None:
        inputs.append(args.witness)
    report = {"phase": args.phase, "n": len(results), "originals": len(semantics), "policy_sha256": policy_hash,
              "decision_from_development": policy["decision"], "bootstrap_draws": args.bootstrap,
              "screen_predictions_sha256": screen_hash, "visual_protocol": "only documented audio-free speaker tracks",
              "inputs_sha256": {str(path.resolve()): digest(path) for path in inputs},
              "baseline_origins": dict(Counter(row["baseline_source"] or "unspecified" for row in results)),
              "groups": {name: summarize(group, args.bootstrap) for name, group in groups.items()}}
    write_atomic(args.predictions, results, lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(results)} paired rows from {len(semantics)} originals ({args.phase}).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name in ("fit", "screen", "confirm"):
        phase = phases.add_parser(name)
        phase.add_argument("--baseline", type=Path, action="append", required=True)
        phase.add_argument("--semantics", type=Path, required=True)
        phase.add_argument("--policy", type=Path, required=True)
        if name != "fit":
            phase.add_argument("--witness", type=Path, help="Validated silent speaker evidence for the whole cohort")
            phase.add_argument("--predictions", type=Path, required=True)
            phase.add_argument("--report", type=Path, required=True)
            phase.add_argument("--bootstrap", type=int, default=5000)
        if name == "confirm":
            phase.add_argument("--screen-predictions", type=Path, required=True)
    args = parser.parse_args()
    inputs = [*args.baseline, args.semantics]
    outputs = [args.policy]
    if args.phase != "fit":
        if args.bootstrap < 1:
            parser.error("--bootstrap must be positive")
        inputs.append(args.policy)
        if args.witness is not None:
            inputs.append(args.witness)
        outputs = [args.predictions, args.report]
    if args.phase == "confirm":
        inputs.append(args.screen_predictions)
    resolved_outputs = {path.resolve() for path in outputs}
    if (len(resolved_outputs) != len(outputs) or resolved_outputs.intersection(path.resolve() for path in inputs)
            or any(path.exists() for path in resolved_outputs)):
        parser.error("Choose new, distinct outputs that do not overwrite inputs or prior experiment results")
    review_hash, evaluator_hash = digest(Path(stance_review.__file__)), digest(Path(__file__))
    if args.phase == "fit":
        lock_policy(args, review_hash, evaluator_hash)
    else:
        evaluate_phase(args, review_hash, evaluator_hash)


if __name__ == "__main__":
    main()
