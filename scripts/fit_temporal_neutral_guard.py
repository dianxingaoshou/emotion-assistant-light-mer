"""Calibrate static and temporal neutral protection with leave-source-out predictions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from emotion_assistant import temporal_neutral_guard as guard
from scripts.capture_light_mer_modal_contribution import text_hash
from scripts.evaluate_modal_contribution import MEDIA_ID, digest, identity, rows, write_atomic


THRESHOLDS = (.50, .60, .67, .75, .80, .85, .90, .95)
NEUTRAL_LOSS_COST = 3
RIDGE = 1.


def index(path):
    found = {}
    for row in rows(path):
        key = identity(row)
        if key in found or row["dataset"] not in {"chsims", "cmma"} or row["condition"] != "no_text":
            raise ValueError(f"Repeated or invalid calibration row: {key}")
        found[key] = row
    if not found or len({row["sha256"] for row in found.values()}) != len(found):
        raise ValueError("Calibration originals must be non-empty and unique")
    return found


def observations(baseline_path, evidence_path):
    baseline, evidence = index(baseline_path), index(evidence_path)
    if baseline.keys() != evidence.keys():
        raise ValueError("Calibration windows do not exactly cover the frozen comparisons")
    result = []
    for key, row in baseline.items():
        probe = evidence[key]
        if (any(row[name] != probe[name] for name in MEDIA_ID) or probe["transcript_sha256"] != text_hash("")
                or not guard.is_eligible(row["unguarded"], row["guarded"])):
            raise ValueError(f"Mispaired, text-bearing or ineligible temporal evidence: {key}")
        result.append((row, probe))
    return result


def fit_probability(x, y):
    x, y = np.asarray(x), np.asarray(y, dtype=np.float64)
    prior = float(np.log((y.sum() + .5) / (len(y) - y.sum() + .5)))
    if not len(y) or len(np.unique(y)) < 2:
        return np.zeros(x.shape[1]), prior

    def objective(theta):
        w, intercept = theta[:-1], theta[-1]
        z = x @ w + intercept
        error = expit(z) - y
        loss = (np.logaddexp(0, z) - y * z).sum() + .5 * RIDGE * np.dot(w, w)
        return float(loss), np.r_[x.T @ error + RIDGE * w, error.sum()]

    fit = minimize(objective, np.r_[np.zeros(x.shape[1]), prior], jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * x.shape[1] + [(None, None)])
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Temporal protection calibration failed: {fit.message}")
    return fit.x[:-1], float(fit.x[-1])


def audit(examples, scores, threshold):
    by_source, correct_class = defaultdict(int), Counter()
    corrected = broken = wrong_to_wrong = 0
    for case, probability in zip(examples, scores, strict=True):
        if probability <= threshold:
            continue
        by_source[case["source"]] += case["gain"]
        corrected += case["gain"] > 0
        broken += case["gain"] < 0
        wrong_to_wrong += case["gain"] == 0
        if case["gain"] > 0:
            correct_class[case["truth"]] += 1
    net = corrected - broken
    return {"threshold": threshold, "changed": int(corrected + broken + wrong_to_wrong), "corrected": int(corrected),
            "broken_neutral": int(broken), "wrong_to_wrong": int(wrong_to_wrong), "net_correct": int(net),
            "corrected_by_class": dict(correct_class), "sources": len(by_source),
            "eligible": corrected >= 2 and not broken and net - max(by_source.values(), default=0) > 0}


def fit_mode(records, mode):
    names = guard.FEATURES[mode]
    examples, exclusions = [], Counter()
    for old, probe in records:
        features, reason = guard.evidence_features(old["unguarded"], old["guarded"], probe, mode)
        if features is None:
            exclusions[reason] += 1
            continue
        gain = int(old["truth"] == old["unguarded"]["label"]) - int(old["truth"] == "neutral")
        examples.append({"x": features, "gain": gain, "truth": old["truth"], "source": f"{old['dataset']}/{old['source']}"})
    x = np.asarray([row["x"] for row in examples], dtype=np.float64).reshape(-1, len(names))
    y = np.asarray([row["gain"] for row in examples])
    groups = [row["source"] for row in examples]
    trials = []
    if len(set(groups)) >= 5:
        scores = np.zeros(len(examples))
        for train, held in GroupKFold(n_splits=5).split(x, groups=groups):
            informative = train[y[train] != 0]
            w, b = fit_probability(x[informative], y[informative] > 0)
            scores[held] = expit(x[held] @ w + b)
        trials = [audit(examples, scores, threshold) for threshold in THRESHOLDS]

    supported = [trial for trial in trials if trial["eligible"]]
    active = [trial for trial in trials if trial["changed"]]

    def priority(trial):
        return (trial["corrected"] - NEUTRAL_LOSS_COST * trial["broken_neutral"], -trial["broken_neutral"],
                trial["corrected"], trial["threshold"])

    selected = max(supported or active, key=priority, default=None)
    w, b = fit_probability(x[y != 0], y[y != 0] > 0)
    policy = {"version": guard.VERSION, "mode": mode, "feature_names": names, "coefficients": w.tolist(), "intercept": b,
              "decision": "qualified_calibration" if supported else "exploratory_failed_calibration" if active else "disabled_no_support",
              "probability_threshold": selected["threshold"] if selected else None, "selected_cross_validated_trial": selected,
              "cross_validated_trials": trials, "eligible_cases": len(examples), "eligibility_exclusions": dict(exclusions),
              "eligible_gain_histogram": dict(Counter(row["gain"] for row in examples))}
    guard.validate_policy(policy)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--temporal-predictions", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    if args.policy.exists():
        parser.error("The calibration bundle is already locked")
    data = observations(args.baseline, args.temporal_predictions)
    policies = {mode: fit_mode(data, mode) for mode in guard.FEATURES}
    sources = sorted({(row["dataset"], row["source"]) for row, _ in data})
    receipts = (args.baseline, args.temporal_predictions, args.temporal_predictions.parent / "identity.json")
    profile = {"version": guard.VERSION, "code_sha256": digest(Path(guard.__file__)), "fit_code_sha256": digest(Path(__file__)),
               "calibration_sha256": sorted(row["sha256"] for row, _ in data), "calibration_sources": sources,
               "calibration_inputs_sha256": {str(path.resolve()): digest(path) for path in receipts},
               "ridge": RIDGE, "neutral_loss_cost": NEUTRAL_LOSS_COST, "policies": policies}
    write_atomic(args.policy, profile)
    print(json.dumps({mode: {key: policy[key] for key in ("decision", "probability_threshold", "eligible_cases",
                                                        "coefficients", "selected_cross_validated_trial")}
                      for mode, policy in policies.items()}), flush=True)


if __name__ == "__main__":
    main()
