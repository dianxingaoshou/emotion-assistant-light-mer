"""Fit speaker-confirmed neutral protection exclusively on the external originals."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from emotion_assistant import speaker_temporal_guard as guard
from emotion_assistant import temporal_neutral_guard as temporal
from scripts.evaluate_modal_contribution import digest, write_atomic
from scripts.fit_temporal_neutral_guard import audit, fit_probability, observations


THRESHOLDS = (.50, .55, .60, .625, .65, .67, .70, .73, .75, .77, .80, .825, .85, .875, .90, .925, .95)


def calibration_trials(data, veto):
    names = temporal.TEMPORAL_FEATURES
    examples, excluded = [], Counter()
    for row, evidence in data:
        vector, reason = guard.evidence_features(row["unguarded"], row["guarded"], evidence, veto)
        if vector is None:
            excluded[reason] += 1
            continue
        truth = row["truth"]
        gain = int(truth == row["unguarded"]["label"]) - int(truth == "neutral")
        examples.append({"x": vector, "gain": gain, "truth": truth, "dataset": row["dataset"],
                         "source": f"{row['dataset']}/{row['source']}"})
    x = np.asarray([row["x"] for row in examples], dtype=np.float64).reshape(-1, len(names))
    y = np.asarray([row["gain"] for row in examples], dtype=int)
    sources = [row["source"] for row in examples]
    scores = np.zeros(len(examples))
    if len(set(sources)) >= 5:
        for train, held in GroupKFold(n_splits=5).split(x, groups=sources):
            informative = train[y[train] != 0]
            weights, intercept = fit_probability(x[informative], y[informative] > 0)
            scores[held] = expit(x[held] @ weights + intercept)
    trials = []
    for threshold in THRESHOLDS:
        total = audit(examples, scores, threshold)
        by_dataset = Counter(row["dataset"] for row, score in zip(examples, scores, strict=True)
                             if score > threshold and row["gain"] > 0)
        total["corrected_by_dataset"] = dict(by_dataset)
        total["eligible"] = total["eligible"] and set(by_dataset) == {"chsims", "cmma"}
        trials.append(total)
    weights, intercept = fit_probability(x[y != 0], y[y != 0] > 0)
    return {"acoustic_neutral_veto": veto, "eligible_cases": len(examples), "exclusions": dict(excluded),
            "trials": trials, "coefficients": weights.tolist(), "intercept": intercept}


def fit(data):
    candidates = [calibration_trials(data, veto) for veto in (False, True)]
    choices = [(candidate, trial) for candidate in candidates for trial in candidate["trials"] if trial["changed"]]
    qualified = [(candidate, trial) for candidate, trial in choices if trial["eligible"]]

    def priority(choice):
        candidate, trial = choice
        return (trial["corrected"] - 5 * trial["broken_neutral"], -trial["broken_neutral"],
                trial["corrected"], trial["sources"], candidate["acoustic_neutral_veto"], trial["threshold"])

    candidate, selected = max(qualified or choices, key=priority, default=(candidates[1], None))
    policy = {"version": temporal.VERSION, "mode": "temporal", "feature_names": temporal.TEMPORAL_FEATURES,
              "coefficients": candidate["coefficients"], "intercept": candidate["intercept"],
              "acoustic_neutral_veto": candidate["acoustic_neutral_veto"],
              "probability_threshold": selected["threshold"] if selected else None,
              "decision": ("qualified_calibration" if qualified else
                           "exploratory_failed_calibration" if selected else "disabled_no_support"),
              "selected_cross_validated_trial": selected, "profile_audit": candidates}
    temporal.validate_policy(policy)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "speaker-predictions", "policy"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.policy.exists():
        parser.error("Speaker calibration has already been locked")
    records = observations(args.baseline, args.speaker_predictions)
    identity_path = args.speaker_predictions.parent / "identity.json"
    inputs = (args.baseline, args.speaker_predictions, identity_path)
    sources = sorted({(row["dataset"], row["source"]) for row, _ in records})
    policy = fit(records)
    bundle = {"version": guard.VERSION, "code_sha256": digest(Path(guard.__file__)),
              "fit_code_sha256": digest(Path(__file__)), "base_temporal_code_sha256": digest(Path(temporal.__file__)),
              "calibration_sha256": sorted(row["sha256"] for row, _ in records), "calibration_sources": sources,
              "calibration_inputs_sha256": {str(path.resolve()): digest(path) for path in inputs},
              "policies": {"speaker_temporal": policy}}
    write_atomic(args.policy, bundle)
    print(json.dumps({key: policy[key] for key in ("decision", "acoustic_neutral_veto", "probability_threshold",
                                                   "selected_cross_validated_trial")}), flush=True)


if __name__ == "__main__":
    main()
