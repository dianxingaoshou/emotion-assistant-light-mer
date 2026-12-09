"""Evaluate a locked audio-missing repair on paired original-media predictions."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from emotion_assistant import text_visual_repair
from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts.evaluate_modal_contribution import (
    CONDITIONS,
    MEASURES,
    MEDIA_ID,
    SEED,
    _finite,
    _values,
    digest,
    identity,
    load_baseline,
    rows,
    write_atomic,
)
from scripts.evaluate_no_audio_disagreement_review import EMPTY_TEXT_SHA256, NO_AUDIO


ARMS = ("old_guarded", "text_only", "text_visual")
EVIDENCE_FIELDS = ("text", "visual", "visual_quality")
DIAGNOSIS_SOURCES = {"C_2475", "C_2601", "C_2665", "C_2760", "C_2848", "C_2894", "C_2898", "C_2959"}
DIAGNOSIS_IDS = {
    "C_2475/C_2475_U_5", "C_2601/C_2601_U_4", "C_2665/C_2665_U_1", "C_2760/C_2760_U_3",
    "C_2848/C_2848_U_1", "C_2894/C_2894_U_7", "C_2898/C_2898_U_8", "C_2959/C_2959_U_4",
}


def fit_provenance(profile):
    sources, media = set(), set()
    for split in ("training", "development"):
        source_groups = {tuple(pair) for pair in profile[f"{split}_sources"]}
        raw_hashes = set(profile[f"{split}_sha256"])
        if (not source_groups or not raw_hashes or any(len(pair) != 2 for pair in source_groups)
                or sources & source_groups or media & raw_hashes):
            raise ValueError("Model training and development must use identified, disjoint raw sources")
        sources.update(source_groups)
        media.update(raw_hashes)
    return sources, media


def evaluate(baseline, evidence_path, model, profile, *, diagnostic=False):
    forbidden_sources, forbidden_media = fit_provenance(profile)
    evidence = {}
    used_media = {}
    for item in rows(evidence_path):
        key = identity(item)
        source = item["dataset"], item["source"]
        if item["split"] != "test" or item.get("condition", NO_AUDIO) != NO_AUDIO or "audio" in item:
            raise ValueError(f"Expected audio-masked test evidence: {key}")
        if key in evidence or len(item["sha256"]) != 64 or used_media.setdefault(item["sha256"], key) != key:
            raise ValueError(f"Repeated or invalid evidence identity: {key}")
        if source in forbidden_sources or item["sha256"] in forbidden_media:
            raise ValueError(f"Evaluation reuses model training or development data: {key}")
        if not diagnostic and item["dataset"] == "cmma" and item["source"] in DIAGNOSIS_SOURCES:
            raise ValueError(f"Confirmation reuses a diagnosed conversation: {key}")
        original = baseline.get((*key, NO_AUDIO))
        if original is None or any(item[field] != original[field] for field in MEDIA_ID):
            raise ValueError(f"Evidence and baseline identify different originals: {key}")
        fingerprint = item["transcript_sha256"]
        if not fingerprint or fingerprint == EMPTY_TEXT_SHA256 or any(
            original.get(field) != fingerprint for field in ("reference_sha256", "transcript_sha256")
        ):
            raise ValueError(f"Audio-masked transcript does not match both original baseline hashes: {key}")
        evidence[key] = item

    conditions = defaultdict(set)
    results = []
    for original in baseline.values():
        key = identity(original)
        condition = original["condition"]
        item = evidence.get(key)
        if item is None and diagnostic:
            continue
        if item is None or any(item[field] != original[field] for field in MEDIA_ID):
            raise ValueError(f"Condition is unaligned with the frozen original roster: {key}")
        conditions[key].add(condition)
        old = original["guarded"]
        model_input = {field: item[field] for field in EVIDENCE_FIELDS} if condition == NO_AUDIO else {}
        answers = {}
        for arm in ARMS[1:]:
            available = {**model_input, "visual": None, "visual_quality": 0.0} if model_input and arm == "text_only" else model_input
            review = model.predict(condition, old, available, arm)
            if review["label"] not in (*LABELS, None):
                raise ValueError(f"Repair returned an invalid label: {key} / {condition} / {arm}")
            if review["label"] != old["label"] and (condition != NO_AUDIO or old["label"] == "neutral"):
                raise ValueError(f"Repair changed a protected decision: {key} / {condition} / {arm}")
            answers[arm] = review
        results.append({**{field: original[field] for field in MEDIA_ID}, "condition": condition,
                        "old_guarded": old, **answers, "baseline_source": original.get("baseline_source"),
                        "diagnosis_case": item["dataset"] == "cmma" and item["id"] in DIAGNOSIS_IDS,
                        "transcript_sha256": item["transcript_sha256"] if condition == NO_AUDIO else None})

    if not results or conditions.keys() != evidence.keys() or any(mask != CONDITIONS.keys() for mask in conditions.values()):
        raise ValueError("Every evaluated original must have exactly the four paired conditions")
    if not diagnostic and {row["dataset"] for row in results} != {"cmma", "chsims"}:
        raise ValueError("Confirmation requires both CH-SIMS v2 and CMMA test data")
    return results


def _bootstrap_counts(counts_by_source, source_names, draws):
    generator = np.random.default_rng(SEED)
    weights = np.zeros((draws, len(source_names)), dtype=np.int64)
    for dataset in sorted({name[0] for name in source_names}):
        positions = [index for index, key in enumerate(source_names) if key[0] == dataset]
        size = len(positions)
        weights[:, positions] = generator.multinomial(size, np.full(size, 1 / size), size=draws)
    shape = (draws, *counts_by_source.shape[1:])
    return _values((weights @ counts_by_source.reshape(len(source_names), -1)).reshape(shape))


def _paired_summary(scores, samples, pairs):
    before, after = pairs
    delta = dict(zip(MEASURES, map(_finite, scores[after] - scores[before]), strict=True))
    result = {"delta": delta}
    if samples is not None:
        difference = samples[:, after, :] - samples[:, before, :]
        result["ci95"] = {name: np.quantile(column[np.isfinite(column)], [.025, .975]).tolist()
                          if np.isfinite(column).any() else None
                          for name, column in zip(MEASURES, difference.T, strict=True)}
    return result


def summarize(observations, draws):
    grouped = defaultdict(list)
    for row in observations:
        grouped[(row["dataset"], row["source"])].append(row)
    labels = (*LABELS, "no_prediction")
    counts_by_source = np.zeros((len(grouped), len(ARMS), len(LABELS), len(labels)), dtype=np.int64)
    pairs = {arm: {label: Counter() for label in LABELS} for arm in ARMS[1:]}
    reasons = {arm: Counter() for arm in ARMS[1:]}
    for source, originals in enumerate(grouped.values()):
        for row in originals:
            truth = row["truth"]
            before = row["old_guarded"]["label"]
            for arm_index, arm in enumerate(ARMS):
                prediction = row[arm]["label"]
                counts_by_source[source, arm_index, LABELS.index(truth), labels.index(prediction) if prediction in labels else -1] += 1
                if arm not in pairs:
                    continue
                reasons[arm][row[arm]["reason"]] += 1
                if prediction != before:
                    counts = pairs[arm][truth]
                    counts["changed"] += 1
                    counts["corrected"] += prediction == truth
                    counts["broken"] += before == truth
                    counts["wrong_to_wrong"] += prediction != truth and before != truth

    counts = counts_by_source.sum(axis=0)
    scores = _values(counts)
    samples = _bootstrap_counts(counts_by_source, list(grouped), draws) if draws else None
    arms = {}
    for index, arm in enumerate(ARMS):
        metrics = dict(zip(MEASURES, map(_finite, scores[index]), strict=True))
        metrics["confusion"] = {label: dict(zip(labels, counts[index, i].tolist(), strict=True))
                                for i, label in enumerate(LABELS)}
        if arm in pairs:
            metrics["paired_vs_old_guarded"] = _paired_summary(scores, samples, (0, index))
            metrics["paired_vs_old_guarded"]["transitions"] = {
                label: {name: counter[name] for name in ("changed", "corrected", "broken", "wrong_to_wrong")}
                for label, counter in pairs[arm].items()
            }
            metrics["reasons"] = dict(reasons[arm])
        arms[arm] = metrics
    return {"n": len(observations), "sources": len(grouped), "arms": arms,
            "text_visual_vs_text_only": _paired_summary(scores, samples, (1, 2))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "evidence", "profile", "predictions", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--diagnostic", action="store_true", help="Analyze previously examined cases without inference intervals")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("Use a positive bootstrap sample count")
    inputs = (args.baseline, args.evidence, args.profile)
    outputs = {path.resolve() for path in (args.predictions, args.report)}
    if len(outputs) != 2 or outputs.intersection(path.resolve() for path in inputs):
        parser.error("Supply two distinct output files that do not overwrite inputs")

    profile = json.loads(args.profile.read_bytes())
    code_sha = digest(Path(text_visual_repair.__file__))
    if profile["code_sha256"] != code_sha:
        raise ValueError("Repair module changed after the profile was locked")
    results = evaluate(load_baseline(args.baseline), args.evidence, text_visual_repair.TextVisualRepair(profile),
                       profile, diagnostic=args.diagnostic)
    groups = defaultdict(list)
    for row in results:
        dataset, condition = row["dataset"], row["condition"]
        for key in ("all", f"condition/{condition}", f"dataset/{dataset}", f"dataset/{dataset}/{condition}"):
            groups[key].append(row)
    draws = 0 if args.diagnostic else args.bootstrap
    report = {"scope": "historical_diagnosis" if args.diagnostic else "source_independent_confirmation",
              "n": len(results), "bootstrap_draws": draws, "repair_code_sha256": code_sha,
              "inputs_sha256": {name: digest(getattr(args, name)) for name in ("baseline", "evidence", "profile")},
              "baseline_origins": dict(Counter(row["baseline_source"] or "unspecified" for row in results)),
              "groups": {name: summarize(items, draws) for name, items in groups.items()}}
    if args.diagnostic:
        report["diagnosis_cases"] = [row for row in results if row["diagnosis_case"] and row["condition"] == NO_AUDIO]
    write_atomic(args.predictions, results, lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(results)} original-media condition rows ({report['scope']}).", flush=True)


if __name__ == "__main__":
    main()
