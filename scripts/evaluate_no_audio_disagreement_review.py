"""Evaluate a locked Light-MER disagreement policy on paired original-media captures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from emotion_assistant import light_mer_no_audio_review
from emotion_assistant.light_mer_modal_contribution import BLOCKS, LABELS, ModalContributionHead
from scripts.evaluate_modal_contribution import (
    CONDITIONS,
    MEASURES,
    MEDIA_ID,
    SEED,
    _finite,
    _values,
    digest,
    fit_sources,
    identity,
    load_baseline,
    read_features,
    rows,
    write_atomic,
)


ARMS = ("old_guarded", "no_audio_assist")
NO_AUDIO = "no_audio"
EMPTY_TEXT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def provenance(observations):
    return ({(item["dataset"], item["source"]) for item in observations},
            {item["sha256"] for item in observations})


def verify_no_audio_transcript(expected, detail, key):
    fingerprints = {expected[field] for field in ("reference_sha256", "transcript_sha256") if expected.get(field)}
    fingerprint = detail.get("transcript_sha256")
    if (detail.get("transcript_source") != "provided" or not fingerprint or fingerprint == EMPTY_TEXT_SHA256
            or fingerprints != {fingerprint}):
        raise ValueError(f"No-audio baseline and capture must use the same fixed transcript: {key}")


def evaluate_cohort(name, folder, baseline, model, policy, forbidden, *, screen):
    source_groups, media_hashes = forbidden
    expected_conditions = {NO_AUDIO} if screen else CONDITIONS.keys()
    baseline = {key: row for key, row in load_baseline(baseline).items() if row["condition"] in expected_conditions}
    result, consumed = [], set()
    for item in rows(folder / "index.jsonl"):
        if (item["mode"] != "native" or not expected_conditions <= item["views"].keys()
                or not item["views"].keys() <= CONDITIONS.keys()):
            raise ValueError(f"Original-media capture does not cover every requested condition: {identity(item)}")
        if item["split"] != "test" or item["dataset"] not in {"cmma", "chsims"}:
            raise ValueError(f"Evaluation requires official-test originals: {identity(item)}")
        if (item["dataset"], item["source"]) in source_groups or item["sha256"] in media_hashes:
            raise ValueError(f"Evaluation reuses an earlier-stage source or original: {identity(item)}")
        features = read_features(folder, item)
        for condition, detail in item["views"].items():
            if condition not in expected_conditions:
                continue
            key = (*identity(item), condition)
            original = baseline.get(key)
            if original is None or key in consumed or any(item[field] != original[field] for field in MEDIA_ID):
                raise ValueError(f"Unaligned same-media observation: {key}")
            consumed.add(key)
            observed = detail["observed_modalities"]
            if len(observed) != len(set(observed)) or not set(observed) <= CONDITIONS[condition]:
                raise ValueError(f"A withheld modality reached the new head: {key}")
            previous_light = original["light"]
            if detail.get("label") != previous_light.get("label") or set(observed) != set(previous_light["used_modalities"]):
                raise ValueError(f"Frozen Light-MER capture disagrees with baseline label or evidence mask: {key}")
            auxiliary = None
            if condition == NO_AUDIO:
                verify_no_audio_transcript(original, detail, key)
                vectors = {block: features[f"{condition}__{block}"] for block in BLOCKS
                           if f"{condition}__{block}" in features}
                if not observed and vectors:
                    raise ValueError(f"Unobserved input produced Light-MER blocks: {key}")
                auxiliary = model.predict(vectors, observed)
            baseline_prediction = original["guarded"]
            review = light_mer_no_audio_review.review_prediction(condition, baseline_prediction, auxiliary or {}, policy)
            if review["label"] != baseline_prediction["label"] and (
                condition != NO_AUDIO or baseline_prediction["label"] not in {"negative", "positive"}
                or not auxiliary or review["label"] != auxiliary["label"]
            ):
                raise ValueError(f"Review violated the locked missing-audio or neutral protection rule: {key}")
            result.append({**{field: item[field] for field in MEDIA_ID}, "condition": condition, "cohort": name,
                           "old_guarded": baseline_prediction, "no_audio_assist": review, "auxiliary": auxiliary,
                           "baseline_source": original.get("baseline_source"), "used_modalities": observed,
                           "no_audio_transcript_sha256": detail["transcript_sha256"] if condition == NO_AUDIO else None})
    if not result or consumed != baseline.keys():
        raise ValueError(f"Evaluation does not exactly cover the baseline: {name}")
    return result


def summarize(observations, draws):
    grouped = defaultdict(list)
    for row in observations:
        grouped[(row["dataset"], row["source"])].append(row)
    labels = (*LABELS, "no_prediction")
    counts_by_source = np.zeros((len(grouped), len(ARMS), len(LABELS), len(labels)), dtype=np.int64)
    paired = {label: Counter() for label in LABELS}
    diagnostics, reasons = Counter(), Counter()
    for i, group in enumerate(grouped.values()):
        for row in group:
            truth = row["truth"]
            before, after = (row[arm]["label"] for arm in ARMS)
            for j, label in enumerate((before, after)):
                counts_by_source[i, j, labels.index(truth), labels.index(label) if label in LABELS else -1] += 1
            reasons[row["no_audio_assist"]["reason"]] += 1
            auxiliary_label = (row["auxiliary"] or {}).get("label")
            if row["condition"] == NO_AUDIO and before in LABELS and auxiliary_label in LABELS:
                if before != auxiliary_label:
                    diagnostics["valid_disagreements"] += 1
                    diagnostics["protected_neutral_disagreements"] += int(before == "neutral")
                    diagnostics["eligible_polar_disagreements"] += int(before in {"negative", "positive"})
            if before != after:
                paired[truth]["changed"] += 1
                paired[truth]["corrected"] += int(after == truth)
                paired[truth]["broken"] += int(before == truth)
                paired[truth]["wrong_to_wrong"] += int(after != truth and before != truth)

    counts = counts_by_source.sum(axis=0)
    scores = _values(counts)
    generator = np.random.default_rng(SEED)
    source_names = list(grouped)
    weights = np.zeros((draws, len(source_names)), dtype=np.int64)
    for dataset in sorted({name[0] for name in source_names}):
        positions = [i for i, key in enumerate(source_names) if key[0] == dataset]
        size = len(positions)
        weights[:, positions] = generator.multinomial(size, np.full(size, 1 / size), size=draws)
    sampled = _values((weights @ counts_by_source.reshape(len(grouped), -1)).reshape(draws, *counts.shape))
    paired_delta = sampled[:, 1, :] - sampled[:, 0, :]
    intervals = {name: np.quantile(column[np.isfinite(column)], [.025, .975]).tolist()
                 if np.isfinite(column).any() else None for name, column in zip(MEASURES, paired_delta.T, strict=True)}
    arms = {}
    for index, arm in enumerate(ARMS):
        arms[arm] = dict(zip(MEASURES, map(_finite, scores[index]), strict=True))
        arms[arm]["confusion"] = {label: dict(zip(labels, counts[index, i].tolist(), strict=True))
                                  for i, label in enumerate(LABELS)}
    transitions = {label: {key: counter[key] for key in ("changed", "corrected", "broken", "wrong_to_wrong")}
                   for label, counter in paired.items()}
    return {"n": len(observations), "sources": len(grouped), "arms": arms,
            "delta": dict(zip(MEASURES, map(_finite, scores[1] - scores[0]), strict=True)), "paired_ci95": intervals,
            "paired_transitions_by_truth": transitions, "review_reasons": dict(reasons),
            "no_audio_disagreements": {key: diagnostics[key] for key in (
                "valid_disagreements", "protected_neutral_disagreements", "eligible_polar_disagreements")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("screen", "confirmation"), required=True)
    parser.add_argument("--cohort", nargs=3, action="append", required=True, metavar=("NAME", "CAPTURE", "BASELINE"))
    parser.add_argument("--full", type=Path, required=True, help="Locked contribution-head profile")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--screen-predictions", type=Path, help="Earlier CMMA screen predictions to exclude by source")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    screen = args.phase == "screen"
    if args.bootstrap < 1 or bool(args.screen_predictions) == screen:
        parser.error("Use positive bootstrap draws and provide --screen-predictions only for confirmation")
    inputs = [args.full, args.policy, *(Path(path) for _, capture, base in args.cohort
                                       for path in (Path(capture) / "index.jsonl", base))]
    if args.screen_predictions:
        inputs.append(args.screen_predictions)
    output_paths = {args.report.resolve(), args.predictions.resolve()}
    if len(output_paths) != 2 or output_paths.intersection(path.resolve() for path in inputs):
        parser.error("Choose two distinct output paths that do not overwrite inputs")

    profile = json.loads(args.full.read_bytes())
    policy = json.loads(args.policy.read_bytes())
    policy_hash = digest(args.policy)
    light_mer_no_audio_review.validate_policy(policy)
    if not profile.get("estimate_utility") or policy.get("profile_sha256") != digest(args.full):
        raise ValueError("The policy was not locked against this contribution-head profile")
    if policy.get("gate_code_sha256") != digest(Path(light_mer_no_audio_review.__file__)):
        raise ValueError("The review rule changed after development policy lock")
    model = ModalContributionHead(profile)
    used_sources, used_media = fit_sources(profile)
    if not policy["development_sources"] or not policy["development_sha256"]:
        raise ValueError("The locked policy must identify its development sources and media")
    used_sources.update(tuple(pair) for pair in policy["development_sources"])
    used_media.update(policy["development_sha256"])
    screen_hash = None
    if args.screen_predictions:
        screen_rows = rows(args.screen_predictions)
        if not screen_rows or any(row.get("phase") != "screen" or row.get("policy_sha256") != policy_hash
                                  or row["dataset"] != "cmma" or row["condition"] != NO_AUDIO for row in screen_rows):
            raise ValueError("Confirmation must follow a CMMA screen using exactly the same policy")
        screen_sources, screen_media = provenance(screen_rows)
        if used_sources & screen_sources or used_media & screen_media:
            raise ValueError("The frozen policy and screen results overlap")
        used_sources.update(screen_sources)
        used_media.update(screen_media)
        screen_hash = digest(args.screen_predictions)

    outputs, records = [], {}
    groupings = defaultdict(list)
    for name, capture, baseline in args.cohort:
        if name in records:
            raise ValueError(f"Repeated cohort: {name}")
        capture, baseline = Path(capture), Path(baseline)
        observations = evaluate_cohort(name, capture, baseline, model, policy, (used_sources, used_media), screen=screen)
        source_groups, media_hashes = provenance(observations)
        if len(media_hashes) != len({identity(row) for row in observations}):
            raise ValueError(f"Original media repeated under different identifiers: {name}")
        used_sources.update(source_groups)
        used_media.update(media_hashes)
        records[name] = {"capture_sha256": digest(capture / "index.jsonl"), "baseline_sha256": digest(baseline),
                         "originals": len(media_hashes), "source_groups": len(source_groups)}
        for row in observations:
            row.update(phase=args.phase, policy_sha256=policy_hash)
            dataset, condition = row["dataset"], row["condition"]
            for key in ("all", f"condition/{condition}", f"dataset/{dataset}", f"dataset/{dataset}/{condition}"):
                groupings[key].append(row)
            outputs.append(row)

    present = {(row["dataset"], row["condition"]) for row in outputs}
    required = {("cmma", NO_AUDIO)} if screen else {(d, c) for d in ("cmma", "chsims") for c in CONDITIONS}
    if present != required:
        raise ValueError(f"Evaluation is missing requested dataset and condition coverage: {required - present}")
    if len({(*identity(row), row["condition"]) for row in outputs}) != len(outputs):
        raise ValueError("Evaluation cohorts reused an original identifier")
    report = {"phase": args.phase, "n": len(outputs), "bootstrap_draws": args.bootstrap, "inputs": records,
              "profile_sha256": digest(args.full), "policy_sha256": policy_hash,
              "screen_predictions_sha256": screen_hash,
              "review_source_sha256": digest(Path(light_mer_no_audio_review.__file__)),
              "predicted_baseline_origins": dict(Counter(row["baseline_source"] or "unspecified" for row in outputs)),
              "groups": {key: summarize(items, args.bootstrap) for key, items in groupings.items()}}
    write_atomic(args.predictions, outputs, lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(outputs)} paired original-media condition rows in {args.phase}.", flush=True)


if __name__ == "__main__":
    main()
