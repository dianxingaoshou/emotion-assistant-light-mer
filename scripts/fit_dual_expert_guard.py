"""Fit two CH-SIMS modality heads and validate their arbitration on disjoint sources."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from emotion_assistant import dual_expert_guard as guard
from scripts.capture_light_mer_modal_contribution import json_hash, text_hash
from scripts.evaluate_modal_contribution import digest, rows, write_atomic
from scripts.fit_temporal_neutral_guard import audit, observations


EXPERT_REGULARIZATION = (.08, .22, .55, 1.25)
ROUTER_REGULARIZATION = (.12, .35)
MIN_GAIN = (0., .05, .10, .15, .20, .30, .40, .50, .60, .70, .80)


def checked_split(root, split):
    roster_path = root / f"chsims-{split}-roster.jsonl"
    feature_path = root / f"chsims-{split}-features.jsonl"
    receipt_path = root / f"chsims-{split}-feature-receipt.json"
    manifest = list(rows(roster_path))
    materialized = list(rows(feature_path))
    receipt = json.loads(receipt_path.read_bytes())
    protocol = receipt["protocol"]
    if (receipt["id"] != json_hash(protocol) or protocol["split"] != split
            or protocol["n"] != len(manifest)
            or protocol["inputs_sha256"].get(str(roster_path.resolve())) != digest(roster_path)):
        raise ValueError(f"CH-SIMS {split} evidence receipt does not match the roster")
    origin = {row["id"]: row for row in manifest}
    seen = {row["id"] for row in materialized}
    if (not origin or len(origin) != len(manifest) or len(seen) != len(materialized)
            or seen != origin.keys() or len({row["sha256"] for row in manifest}) != len(origin)):
        raise ValueError(f"CH-SIMS {split} features must exactly cover the frozen roster")
    for record in materialized:
        original = origin[record["id"]]
        fields = ("dataset", "source", "media", "sha256", "truth", "truth_audio", "truth_visual", "split")
        if (record["run_id"] != receipt["id"] or any(record[name] != original[name] for name in fields)
                or record["dataset"] != "chsims" or record["split"] != split
                or record["condition"] != "no_text" or record["transcript_sha256"] != text_hash("")
                or any(record[name] not in guard.LABELS for name in ("truth", "truth_audio", "truth_visual"))):
            raise ValueError(f"Invalid modality-supervised original {record['id']}")
    return materialized, (roster_path, feature_path, receipt_path)


def identifiers(records):
    used_hashes = sorted({row["sha256"] for row in records})
    groups = sorted({(row["dataset"], row["source"]) for row in records})
    return used_hashes, groups


def check_isolation(train, validation, calibration):
    sources, hashes = set(), set()
    for records in train, validation, calibration:
        used_hashes, groups = identifiers(records)
        if hashes.intersection(used_hashes) or sources.intersection(groups):
            raise ValueError("Training, expert validation and router calibration must have disjoint sources")
        hashes.update(used_hashes)
        sources.update(groups)


def classifier(x, labels, class_order, regularization, *, balance=False):
    if set(labels) != set(class_order):
        raise ValueError(f"Fold does not cover all outcomes: {Counter(labels)}")
    sample_weight = None
    if balance:
        counts = Counter(labels)
        weight = {label: np.sqrt(len(labels) / (len(class_order) * count)) for label, count in counts.items()}
        sample_weight = [weight[label] for label in labels]
    transform = StandardScaler()
    normalized = transform.fit_transform(x, sample_weight=sample_weight)
    fitted = LogisticRegression(C=regularization, max_iter=1500)
    fitted.fit(normalized, labels, sample_weight=sample_weight)
    order = [list(fitted.classes_).index(name) for name in class_order]
    weights = fitted.coef_[order] / transform.scale_
    intercept = fitted.intercept_[order] - weights @ transform.mean_
    return {"weights": weights.tolist(), "intercept": intercept.tolist()}


def expert_examples(records, modality):
    examples = []
    for row in records:
        vector = guard.modal_vector(row, modality)
        if vector is not None:
            examples.append((vector, row[f"truth_{modality}"], row["source"]))
    return examples


def metric(labels, predictions):
    return {"accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, labels=guard.LABELS, average="macro", zero_division=0),
            "recall": dict(zip(guard.LABELS, recall_score(labels, predictions, labels=guard.LABELS,
                                                         average=None, zero_division=0).tolist(), strict=True)),
            "confusion": confusion_matrix(labels, predictions, labels=guard.LABELS).tolist()}


def top(scores):
    return max(scores, key=scores.get)


def fit_expert(training, validation, modality):
    train = expert_examples(training, modality)
    valid = expert_examples(validation, modality)
    x, labels, groups = zip(*train, strict=True)
    held_x, held_labels, _ = zip(*valid, strict=True)
    trials = []
    for strength in EXPERT_REGULARIZATION:
        held = [""] * len(train)
        for build, score in GroupKFold(n_splits=4).split(x, groups=groups):
            fold = classifier([x[i] for i in build], [labels[i] for i in build], guard.LABELS, strength, balance=True)
            for i in score:
                held[i] = top(guard.probabilities(x[i], fold, guard.LABELS))
        trials.append({"regularization": strength, **metric(labels, held)})
    selected = max(trials, key=lambda trial: (trial["macro_f1"], trial["accuracy"], -trial["regularization"]))
    trained = classifier(x, labels, guard.LABELS, selected["regularization"], balance=True)
    predicted = [top(guard.probabilities(vector, trained, guard.LABELS)) for vector in held_x]
    raw_predicted = [max(guard.LABELS, key=lambda label: vector[guard.MODAL_FEATURES.index(f"{label}_mean")])
                     for vector in held_x]
    expert = {**trained, "feature_names": guard.MODAL_FEATURES, "training_examples": len(train),
              "regularization": selected["regularization"]}
    report = {"validation_total": len(validation), "validation_with_evidence": len(valid),
              "validation_support": dict(Counter(held_labels)), "training_support": dict(Counter(labels)),
              "raw_classifier": metric(held_labels, raw_predicted), "trained_expert": metric(held_labels, predicted),
              "train_source_fold_trials": trials}
    return expert, report


def paired_validation(records, experts):
    correct = Counter()
    label_counts = Counter()
    for row in records:
        predictions = guard.individual_predictions(row, experts)
        if not all(predictions.values()):
            correct["missing_evidence"] += 1
            continue
        audio = top(predictions["audio"][1])
        visual = top(predictions["visual"][1])
        if audio == visual:
            correct["agree"] += 1
            continue
        correct["disagree"] += 1
        label_counts[row["truth"]] += 1
        correct["audio_only_matches_global" if audio == row["truth"] else
                "visual_only_matches_global" if visual == row["truth"] else "neither_matches_global"] += 1
    return {"counts": dict(correct), "disagreement_global_labels": dict(label_counts)}


def labeled_conflict_validation(records, experts):
    cases = [row for row in records if row["truth_audio"] == "neutral" and row["truth_visual"] == "negative"]
    outcomes = Counter()
    retained = Counter()
    for row in cases:
        estimated = guard.individual_predictions(row, experts)
        decisive = {}
        for modality, prediction in estimated.items():
            if prediction is not None:
                decisive[modality] = top(prediction[1])
                retained[f"{modality}_available"] += 1
                retained[f"{modality}_matches_its_annotation"] += decisive[modality] == row[f"truth_{modality}"]
        if len(decisive) != 2:
            continue
        audio_correct = decisive["audio"] == row["truth"]
        visual_correct = decisive["visual"] == row["truth"]
        outcome = ("both" if audio_correct and visual_correct else "audio_only" if audio_correct else
                   "visual_only" if visual_correct else "neither")
        outcomes[outcome] += 1
    return {"originals": len(cases), "global_label_counts": dict(Counter(row["truth"] for row in cases)),
            "branch_label_counts": dict(retained), "paired_match_to_global": dict(outcomes)}


def router_trials(data, experts, family, strength):
    examples = []
    for row, evidence in data:
        predictions = guard.individual_predictions(evidence, experts)
        vector = guard.router_features(row["unguarded"], row["guarded"], predictions, family)
        if vector is None:
            continue
        truth, proposed = row["truth"], row["unguarded"]["label"]
        outcome = "keep_neutral" if truth == "neutral" else "restore_polar" if truth == proposed else "neither"
        examples.append({"x": vector, "truth": truth, "outcome": outcome,
                         "unanimous_neutral": guard.unanimous_neutral(predictions),
                         "source": f"{row['dataset']}/{row['source']}", "dataset": row["dataset"],
                         "gain": int(truth == proposed) - int(truth == "neutral")})
    x = [row["x"] for row in examples]
    y = [row["outcome"] for row in examples]
    groups = [row["source"] for row in examples]
    oof = np.zeros(len(x), dtype=float)
    for build, held in GroupKFold(n_splits=5).split(x, groups=groups):
        fitted = classifier([x[i] for i in build], [y[i] for i in build], guard.OUTCOMES, strength)
        for i in held:
            estimated = guard.probabilities(x[i], fitted, guard.OUTCOMES)
            oof[i] = estimated["restore_polar"] - estimated["keep_neutral"]
    model = classifier(x, y, guard.OUTCOMES, strength)
    trials = []
    for unanimous in (False, True):
        scores = np.where([unanimous and row["unanimous_neutral"] for row in examples], -1., oof)
        for margin in MIN_GAIN:
            trial = audit(examples, scores, margin)
            by_dataset = {}
            for dataset in ("chsims", "cmma"):
                included = [row["dataset"] == dataset for row in examples]
                associated = [row for row, include in zip(examples, included, strict=True) if include]
                by_dataset[dataset] = audit(associated, scores[included], margin)
            trial["eligible"] = (trial["eligible"] and set(trial["corrected_by_class"]) == {"positive", "negative"}
                                 and all(stats["corrected"] > 0 for stats in by_dataset.values()))
            trials.append({**trial, "by_dataset": by_dataset, "preserve_unanimous_neutral": unanimous})
    details = {"family": family, "regularization": strength, "scored": len(x), "oof_min": float(oof.min()),
               "oof_max": float(oof.max()), "unanimous_neutral": sum(row["unanimous_neutral"] for row in examples),
               "trials": trials}
    return details, model


def fit_router(data, experts):
    variants = [router_trials(data, experts, family, strength) for family in guard.ROUTER_FEATURES
                for strength in ROUTER_REGULARIZATION]
    active = [(details, model, trial) for details, model in variants for trial in details["trials"] if trial["changed"]]
    qualified = [item for item in active if item[2]["eligible"]]

    def priority(item):
        details, _, trial = item
        return (trial["corrected"] - 2 * trial["broken_neutral"], -trial["broken_neutral"],
                min(counts["net_correct"] for counts in trial["by_dataset"].values()),
                min(trial["corrected_by_class"].get(cl, 0) for cl in ("negative", "positive")),
                trial["preserve_unanimous_neutral"], details["family"] == "experts_only", trial["threshold"])

    details, model, selected = max(qualified or active, key=priority, default=(*variants[0], None))
    router = {**model, "family": details["family"], "feature_names": guard.ROUTER_FEATURES[details["family"]],
              "preserve_unanimous_neutral": selected["preserve_unanimous_neutral"] if selected else True,
              "min_expected_gain": selected["threshold"] if selected else None}
    decision = ("qualified_calibration" if qualified else
                "exploratory_failed_calibration" if selected else "disabled_no_support")
    return router, decision, selected, [details for details, _ in variants]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("expert-data", "baseline", "speaker-predictions", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.policy.exists():
        parser.error("Dual-expert policy has already been locked")
    training, train_paths = checked_split(args.expert_data, "train")
    validation, valid_paths = checked_split(args.expert_data, "valid")
    data = observations(args.baseline, args.speaker_predictions)
    calibration = [row for row, _ in data]
    check_isolation(training, validation, calibration)

    selected = {modality: fit_expert(training, validation, modality) for modality in guard.MODALITIES}
    experts = {modality: item[0] for modality, item in selected.items()}
    validation_metrics = {modality: item[1] for modality, item in selected.items()}
    validation_metrics["against_global_label"] = {"trained_heads": paired_validation(validation, experts),
                                                  "raw_classifiers": paired_validation(validation, None)}
    validation_metrics["manual_audio_neutral_visual_negative"] = labeled_conflict_validation(validation, experts)
    router, decision, trial, all_trials = fit_router(data, experts)
    _, raw_decision, raw_trial, _ = fit_router(data, None)
    policy = {"version": guard.VERSION, "labels": guard.LABELS, "outcomes": guard.OUTCOMES, "experts": experts,
              "router": router, "decision": decision, "selected_cross_validated_trial": trial}
    guard.validate_policy(policy)

    training_hashes, training_sources = identifiers(training)
    validation_hashes, validation_sources = identifiers(validation)
    calibration_hashes, calibration_sources = identifiers(calibration)
    calibration_paths = (args.baseline, args.speaker_predictions, args.speaker_predictions.parent / "identity.json")
    bundle = {"version": guard.VERSION, "code_sha256": digest(Path(guard.__file__)),
              "fit_code_sha256": digest(Path(__file__)), "policy": policy, "development_trials": all_trials,
              "raw_head_control": {"decision": raw_decision, "selected_cross_validated_trial": raw_trial},
              "expert_training_sha256": training_hashes, "expert_training_sources": training_sources,
              "expert_validation_sha256": validation_hashes, "expert_validation_sources": validation_sources,
              "calibration_sha256": calibration_hashes, "calibration_sources": calibration_sources,
              "expert_validation_metrics": validation_metrics,
              "expert_inputs_sha256": {str(p.resolve()): digest(p) for p in (*train_paths, *valid_paths)},
              "calibration_inputs_sha256": {str(p.resolve()): digest(p) for p in calibration_paths}}
    write_atomic(args.policy, bundle)
    print(json.dumps({"training": len(training), "validation": len(validation), "calibration": len(calibration),
                      "decision": decision, "selected_cross_validated_trial": trial}), flush=True)


if __name__ == "__main__":
    main()
