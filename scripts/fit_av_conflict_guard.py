"""Calibrate signed audio-visual conflict features on source-grouped development clips."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from emotion_assistant import av_conflict_guard as guard
from scripts.evaluate_modal_contribution import digest, write_atomic
from scripts.fit_temporal_neutral_guard import audit, observations


MIN_GAIN_GRID = (0., .04, .08, .12, .16, .20, .25, .30, .40, .50, .60, .70, .80)
REGULARIZATION = .20
MASK_WEIGHT = .20


def examples(data, family):
    result = []
    for row, probe in data:
        raw, _ = guard.features(row["unguarded"], row["guarded"], probe, family)
        if raw is None:
            continue
        predicted, truth = row["unguarded"]["label"], row["truth"]
        outcome = ("preserve_neutral" if truth == "neutral" else "restore_polar" if truth == predicted else "neither")
        voice, face = guard.observed_windows(probe, predicted)
        masked = [guard.features(row["unguarded"], row["guarded"], probe, family, omit=modality)[0]
                  for modality in ("voice", "face")] if any(voice) and any(face) else []
        result.append({"x": raw, "masked": masked, "outcome": outcome, "dataset": row["dataset"],
                       "source": f"{row['dataset']}/{row['source']}", "truth": truth,
                       "gain": int(truth == predicted) - int(truth == "neutral"),
                       "pattern": guard.conflict_pattern(row["unguarded"], probe)})
    return result


def fit_classifier(x, y, weights=None):
    if set(y) != set(guard.OUTCOMES):
        raise ValueError("Every calibration fold requires all three paired outcomes")
    transformer = StandardScaler()
    normalized = transformer.fit_transform(x, sample_weight=weights)
    classifier = LogisticRegression(C=REGULARIZATION, max_iter=1000)
    classifier.fit(normalized, y, sample_weight=weights)
    indexed = [list(classifier.classes_).index(outcome) for outcome in guard.OUTCOMES]
    scaled = classifier.coef_[indexed] / transformer.scale_
    intercept = classifier.intercept_[indexed] - scaled @ transformer.mean_
    return {"weights": scaled.tolist(), "intercept": intercept.tolist()}


def fit_experts(rows):
    result = {}
    for modality in ("voice", "face"):
        observed = [(guard.expert_features(row["x"], modality), row["outcome"]) for row in rows]
        x, y = zip(*((vector, outcome) for vector, outcome in observed if vector is not None), strict=True)
        result[modality] = fit_classifier(x, y)
    return result


def transformed(row, experts):
    vectors = [row["x"], *row["masked"]]
    return [guard.with_experts(vector, experts)[0] for vector in vectors] if experts is not None else vectors


def fit_model(rows, family):
    x, y, weights = [], [], []
    expert_model = None
    if family == "experts":
        cv_inputs = {}
        groups = [row["source"] for row in rows]
        for train, held in GroupKFold(n_splits=4).split(rows, groups=groups):
            cross_fit = fit_experts([rows[i] for i in train])
            for i in held:
                cv_inputs[i] = transformed(rows[i], cross_fit)
        expert_model = fit_experts(rows)
    else:
        cv_inputs = {i: transformed(row, None) for i, row in enumerate(rows)}
    for i, row in enumerate(rows):
        values = cv_inputs[i]
        x.extend(values)
        y.extend([row["outcome"]] * len(values))
        weights.extend([1., *([MASK_WEIGHT] * len(row["masked"]))])
    trained = fit_classifier(x, y, weights)
    return {"version": guard.VERSION, "family": family, "outcomes": guard.OUTCOMES,
            "feature_names": guard.FEATURES[family], **trained,
            **({"experts": expert_model} if expert_model is not None else {})}


def expected_gain(rows, model):
    estimates = [guard.probabilities(transformed({**row, "masked": []}, model.get("experts"))[0], model)
                 for row in rows]
    return np.asarray([score["restore_polar"] - score["preserve_neutral"] for score in estimates])


def family_trials(data, family):
    rows = examples(data, family)
    groups = [row["source"] for row in rows]
    oof = np.zeros(len(rows))
    for train, held in GroupKFold(n_splits=5).split(rows, groups=groups):
        model = fit_model([rows[i] for i in train], family)
        oof[held] = expected_gain([rows[i] for i in held], model)
    trials = []
    for margin in MIN_GAIN_GRID:
        trial = audit(rows, oof, margin)
        trial["min_expected_gain"] = trial.pop("threshold")
        by_dataset = {name: audit([row for row in rows if row["dataset"] == name],
                                  oof[[row["dataset"] == name for row in rows]], margin)
                      for name in sorted({row["dataset"] for row in rows})}
        trial["by_dataset"] = by_dataset
        trial["eligible"] = trial["eligible"] and all(stats["corrected"] > 0 for stats in by_dataset.values())
        trials.append(trial)
    pattern_truth = {}
    for pattern in sorted({row["pattern"] for row in rows}):
        pattern_truth[pattern] = dict(Counter(row["truth"] for row in rows if row["pattern"] == pattern))
    stats = {"family": family, "records_with_observed_evidence": len(rows), "source_groups": len(set(groups)),
             "outcome_counts": dict(Counter(row["outcome"] for row in rows)), "pattern_truth": pattern_truth,
             "held_source_gain_range": [float(oof.min()), float(oof.max())], "trials": trials}
    return stats, fit_model(rows, family)


def fit(data, objective):
    candidates = [family_trials(data, family) for family in guard.FEATURES]
    active = [(stats, model, trial) for stats, model in candidates for trial in stats["trials"] if trial["changed"]]
    qualified = [choice for choice in active if choice[2]["eligible"]]

    support = Counter(row["truth"] for row, _ in data)

    def priority(choice):
        stats, _, trial = choice
        if objective == "mean_recall":
            mean_recall_gain = (trial["corrected_by_class"].get("negative", 0) / support["negative"]
                                + trial["corrected_by_class"].get("positive", 0) / support["positive"]
                                - trial["broken_neutral"] / support["neutral"]) / 3
            return (mean_recall_gain, trial["net_correct"], -trial["broken_neutral"], trial["min_expected_gain"])
        return (trial["corrected"] - 2 * trial["broken_neutral"], -trial["broken_neutral"], trial["corrected"],
                stats["family"] == "experts", trial["min_expected_gain"])

    _, model, trial = max(qualified or active, key=priority, default=(*candidates[-1], None))
    decision = "qualified_calibration" if qualified else "exploratory_failed_calibration" if active else "disabled_no_support"
    policy = {**model, "min_expected_gain": trial["min_expected_gain"] if trial else None,
              "decision": decision, "selected_cross_validated_trial": trial}
    guard.validate_policy(policy)
    return policy, [stats for stats, _ in candidates]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "speaker-predictions", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--objective", choices=("neutral_first", "mean_recall"), default="neutral_first")
    args = parser.parse_args()
    if args.policy.exists():
        parser.error("Audio-visual conflict policy already locked")
    data = observations(args.baseline, args.speaker_predictions)
    policy, trial_records = fit(data, args.objective)
    inputs = (args.baseline, args.speaker_predictions, args.speaker_predictions.parent / "identity.json")
    bundle = {"version": guard.VERSION, "code_sha256": digest(Path(guard.__file__)),
              "fit_code_sha256": digest(Path(__file__)), "policy": policy, "development_trials": trial_records,
              "selection_objective": args.objective,
              "calibration_sha256": sorted(row["sha256"] for row, _ in data),
              "calibration_sources": sorted({(row["dataset"], row["source"]) for row, _ in data}),
              "calibration_inputs_sha256": {str(path.resolve()): digest(path) for path in inputs}}
    write_atomic(args.policy, bundle)
    print(json.dumps({key: policy[key] for key in ("family", "decision", "min_expected_gain",
                                                   "selected_cross_validated_trial")}), flush=True)


if __name__ == "__main__":
    main()
