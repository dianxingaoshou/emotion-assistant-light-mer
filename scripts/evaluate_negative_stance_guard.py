"""Evaluate a grounded negative-stance veto without changing the frozen stance rule."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from emotion_assistant import negative_stance_guard, stance_review
from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts import evaluate_stance_review
from scripts.benchmark_wemm_light_mer import json_hash
from scripts.capture_light_mer_modal_contribution import original_reference, text_hash
from scripts.evaluate_modal_contribution import MEDIA_ID, MEASURES, _finite, _values, digest, identity, rows, write_atomic
from scripts.evaluate_stance_review import NO_AUDIO, SEMANTIC_FIELDS, provenance, read_inputs, read_witness, source_key
from scripts.evaluate_text_visual_repair import _bootstrap_counts, _paired_summary


ARMS = ("old_guarded", "stance_review", "negative_guard")
TRANSITIONS = ("changed", "corrected", "broken", "wrong_to_wrong")


def receipt_for(path):
    return path.with_suffix(path.suffix + ".identity.json")


def checked_capture(path):
    receipt = json.loads(receipt_for(path).read_bytes())
    plan = receipt["plan"]
    files = plan["files"]
    if (receipt["run_id"] != json_hash(plan) or plan["model"] != stance_review.MODEL
            or plan["digest"] != stance_review.MODEL_DIGEST or not files):
        raise ValueError(f"Unexpected local model or invalid capture receipt: {path}")
    for name, sha in files.items():
        if digest(Path(name)) != sha:
            raise ValueError(f"File differs from the frozen capture receipt: {name}")
    return receipt["run_id"], plan


def capture_transcripts(files, semantics):
    transcripts = {}
    for path in (Path(entry) for entry in files):
        if path.suffix != ".jsonl":
            continue
        for record in rows(path):
            if record.get("condition") != NO_AUDIO or "transcript" not in record:
                continue
            key = identity(record)
            item = semantics.get(key)
            if item is None:
                continue
            if any(record[field] != item[field] for field in MEDIA_ID):
                raise ValueError(f"Probe receipt roster refers to a different original: {key}")
            transcript = original_reference(record)
            if (key in transcripts and transcripts[key] != transcript
                    or text_hash(transcript) != item["reference_sha256"]):
                raise ValueError(f"Probe receipt roster refers to a different transcript: {key}")
            transcripts[key] = transcript
    if transcripts.keys() != semantics.keys():
        raise ValueError("Probe receipt rosters do not attest every fixed transcript")
    return transcripts


def read_probe(path, semantics):
    run_id, plan = checked_capture(path)
    code = Path(negative_stance_guard.__file__).resolve()
    if (plan["files"].get(str(code)) != digest(code)
            or plan["probe_version"] != negative_stance_guard.VERSION):
        raise ValueError("Negative probe capture and evaluation use different code")
    transcripts = capture_transcripts(plan["files"], semantics)
    evidence = {}
    for row in rows(path):
        key = identity(row)
        item = semantics.get(key)
        if (key in evidence or item is None or row.get("condition", NO_AUDIO) != NO_AUDIO
                or row.get("run_id") != run_id or row["reference_sha256"] != item["reference_sha256"]
                or any(row[field] != item[field] for field in MEDIA_ID)):
            raise ValueError(f"Negative cue probe does not match the captured original and fixed transcript: {key}")
        probe = row["evidence"]
        if not isinstance(probe, dict) or probe.get("status") not in {
                "ok", "invalid_response", "service_error", "no_usable_text",
        }:
            raise ValueError(f"Negative probe did not return a documented status: {key}")
        if probe["status"] == "ok":
            details = {name: probe[name] for name in ("verdict", "cue_type", "quote")}
            if negative_stance_guard.validate_evidence(details, transcripts[key]) != probe:
                raise ValueError(f"Negative cue probe lacks a verbatim witness: {key}")
        fixed = item["semantics"]
        if fixed.get("status") == "ok":
            fields = {field: fixed[field] for field in SEMANTIC_FIELDS if field != "status"}
            if stance_review.validate_semantics(fields, transcripts[key]) != fixed:
                raise ValueError(f"Stance analysis lacks a verbatim witness: {key}")
        evidence[key] = probe
    if evidence.keys() != semantics.keys():
        raise ValueError("Negative cue probe must cover precisely the frozen original cohort")
    return evidence


def evaluate(baseline, semantics, negative_evidence, policy, witness):
    predictions = evaluate_stance_review.evaluate(baseline, semantics, policy, witness)
    for row in predictions:
        condition = row["condition"]
        old, stance = (row[name] for name in ARMS[:2])
        key = identity(row)
        probe = negative_evidence[key] if condition == NO_AUDIO else None
        visual = witness.get(key) if condition == NO_AUDIO else None
        guard = negative_stance_guard.review_prediction(
            condition, old, row["semantics"], policy, probe, visual=visual,
        )
        result = guard["label"], guard["scores"]
        old_decision = old["label"], old["scores"]
        stance_decision = stance["label"], stance["scores"]
        if result not in (old_decision, stance_decision) or not guard["reason"]:
            raise ValueError(f"Negative cue guard must preserve or veto the frozen stance decision: {key}")
        if guard.get("visual_used") and (not visual or visual["label"] not in LABELS):
            raise ValueError(f"Negative cue guard consumed uncertified visual evidence: {key}")
        if probe is not None and stance_decision != old_decision:
            clear = probe["status"] == "ok" and probe["verdict"] == "absent"
            if result != (stance_decision if clear else old_decision):
                raise ValueError(f"Negative cue guard continued without a clear probe: {key}")
        row.update(negative_guard=guard, negative_evidence=probe)
    return predictions


def summarize(observations, draws):
    grouped = defaultdict(list)
    for row in observations:
        grouped[source_key(row)].append(row)
    labels = (*LABELS, "no_prediction")
    counts = np.zeros((len(grouped), len(ARMS), len(LABELS), len(labels)), dtype=np.int64)
    pairs = ((0, 1), (0, 2), (1, 2))
    switches = {pair: {truth: Counter() for truth in LABELS} for pair in pairs}
    for source_index, originals in enumerate(grouped.values()):
        for row in originals:
            truth = row["truth"]
            decisions = [row[arm]["label"] for arm in ARMS]
            for i, label in enumerate(decisions):
                counts[source_index, i, LABELS.index(truth), labels.index(label) if label in labels else -1] += 1
            for pair, by_truth in switches.items():
                before, after = (decisions[i] for i in pair)
                if before != after:
                    counter = by_truth[truth]
                    counter["changed"] += 1
                    counter["corrected"] += after == truth
                    counter["broken"] += before == truth
                    counter["wrong_to_wrong"] += before != truth and after != truth

    total = counts.sum(axis=0)
    scores = _values(total)
    samples = _bootstrap_counts(counts, list(grouped), draws)
    arms = {}
    for i, arm in enumerate(ARMS):
        arms[arm] = dict(zip(MEASURES, map(_finite, scores[i]), strict=True))
        arms[arm]["confusion"] = {truth: dict(zip(labels, total[i, j].tolist(), strict=True))
                                 for j, truth in enumerate(LABELS)}
        negative_n = int(total[i, 0].sum())
        arms[arm]["negative_recall"] = float(total[i, 0, 0] / negative_n) if negative_n else None
        if i:
            arms[arm]["reasons"] = dict(Counter(row[arm]["reason"] for row in observations))
    for pair, by_truth in switches.items():
        before, after = (ARMS[i] for i in pair)
        transitions = {truth: {name: values[name] for name in TRANSITIONS} for truth, values in by_truth.items()}
        arms[after][f"paired_vs_{before}"] = {**_paired_summary(scores, samples, pair), "transitions": transitions}
    probes = Counter(probe.get("verdict", probe["status"]) for row in observations
                     if (probe := row["negative_evidence"]) is not None)
    return {"n": len(observations), "sources": len(grouped), "arms": arms, "probe_verdicts": dict(probes),
            "visual_evidence": {"certified": sum(row["verified_speaker"] for row in observations),
                                "consumed": sum(bool(row["negative_guard"].get("visual_used")) for row in observations)}}


def history_paths(policy, additional):
    latest = [policy.parent / "roster" / name for name in ("cmma-screen.jsonl", "confirm.jsonl")]
    earlier = [policy.parent.parent / stage / "roster" / name for stage, name in (
        ("no-audio-assist", "cmma-screen.jsonl"), ("no-audio-assist", "confirm.jsonl"),
        ("text-visual-repair", "confirm.jsonl"),
    )]
    strict = {path.resolve() for path in (*latest, *additional) if path.is_file()}
    known = sorted(strict | {path.resolve() for path in earlier if path.is_file()})
    return strict, known


def run(args):
    policy, blocked_sources, blocked_media = evaluate_stance_review.check_policy(
        args.policy, digest(Path(stance_review.__file__)), digest(Path(evaluate_stance_review.__file__)),
    )
    if policy["neutral_log_odds_bonus"] != 1.0:
        raise ValueError("The experiment requires the original frozen 1.0 stance bonus")
    policy_hash = digest(args.policy)
    lock = {"policy_sha256": policy_hash, "negative_guard_sha256": digest(Path(negative_stance_guard.__file__)),
            "evaluator_sha256": digest(Path(__file__))}
    strict_history, history = history_paths(args.policy, args.history)
    prior_rows = {path: rows(path) for path in history}
    history_sources, history_media = provenance([row for items in prior_rows.values() for row in items])
    blocked_sources |= {source_key(row) for path in strict_history for row in prior_rows[path]
                        if row["dataset"] == "cmma"}
    blocked_media |= {row["sha256"] for items in prior_rows.values() for row in items if row["dataset"] == "cmma"}
    screen_hash = None
    if args.phase == "confirm":
        screen_sources, screen_media = evaluate_stance_review.check_screen(
            args.screen_predictions, policy_hash, blocked_sources, blocked_media,
        )
        if any(any(row.get(key) != sha for key, sha in lock.items()) for row in rows(args.screen_predictions)):
            raise ValueError("Screen predictions were produced by a different frozen negative guard")
        blocked_sources |= screen_sources
        blocked_media |= screen_media
        screen_hash = digest(args.screen_predictions)

    checked_capture(args.semantics)
    baseline, semantics = read_inputs(args.baseline, args.semantics, args.phase, blocked_sources, blocked_media)
    probe = read_probe(args.negative_evidence, semantics)
    witness = read_witness(args.witness, semantics)
    results = evaluate(baseline, semantics, probe, policy, witness)
    groups = defaultdict(list)
    for row in results:
        row.update(phase=args.phase, **lock)
        dataset, condition = row["dataset"], row["condition"]
        for key in ("all", f"condition/{condition}", f"dataset/{dataset}", f"dataset/{dataset}/{condition}"):
            groups[key].append(row)
    inputs = [*args.baseline, args.policy, args.semantics, receipt_for(args.semantics), args.negative_evidence,
              receipt_for(args.negative_evidence), *history, *filter(None, (args.witness, args.screen_predictions))]
    current_sources, current_media = provenance(list(semantics.values()))
    report = {"phase": args.phase, "n": len(results), "originals": len(semantics), **lock,
              "screen_predictions_sha256": screen_hash, "bootstrap_draws": args.bootstrap,
              "baseline_origins": dict(Counter(row["baseline_source"] or "unspecified" for row in results)),
              "history_overlap": {"sources": sorted(current_sources & history_sources),
                                  "originals": len(current_media & history_media),
                                  "blocked_cmma_source_rosters": sorted(str(path) for path in strict_history)},
              "inputs_sha256": {str(path.resolve()): digest(path) for path in inputs},
              "groups": {name: summarize(group, args.bootstrap) for name, group in groups.items()}}
    write_atomic(args.predictions, results, lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(results)} paired rows from {len(semantics)} originals ({args.phase}).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name in ("screen", "confirm"):
        phase = phases.add_parser(name)
        phase.add_argument("--baseline", type=Path, action="append", required=True)
        phase.add_argument("--semantics", type=Path, required=True)
        phase.add_argument("--negative-evidence", type=Path, required=True)
        phase.add_argument("--policy", type=Path, required=True)
        phase.add_argument("--witness", type=Path)
        phase.add_argument("--history", type=Path, action="append", default=[])
        phase.add_argument("--predictions", type=Path, required=True)
        phase.add_argument("--report", type=Path, required=True)
        phase.add_argument("--bootstrap", type=int, default=5000)
        if name == "confirm":
            phase.add_argument("--screen-predictions", type=Path, required=True)
        else:
            phase.set_defaults(screen_predictions=None)
    args = parser.parse_args()
    outputs = {args.predictions.resolve(), args.report.resolve()}
    if len(outputs) != 2 or any(path.exists() for path in outputs) or args.bootstrap < 1:
        parser.error("Choose two new output paths and a positive bootstrap sample count")
    if any(not path.is_file() for path in args.history):
        parser.error("A named history roster does not exist")
    run(args)


if __name__ == "__main__":
    main()
