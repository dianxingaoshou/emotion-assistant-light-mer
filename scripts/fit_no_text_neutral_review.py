"""Fit a monotone rescue estimator from non-MER calibration originals."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from emotion_assistant import no_text_neutral_review as review
from scripts.evaluate_modal_contribution import MEDIA_ID, digest, identity, rows, write_atomic


TRIAL_THRESHOLDS = (.40, .45, .50, .60, .70, .80)
EMPTY_HASH = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
RIDGE = 1.0


def collect(inputs):
    combined, files, media_hashes = {}, {}, set()
    for probe_path, baseline_path in inputs:
        probes, baselines = {}, {}
        for target, path in ((probes, probe_path), (baselines, baseline_path)):
            for item in rows(path):
                key = identity(item)
                if key in target or item["dataset"] not in {"chsims", "cmma"} or item["condition"] != "no_text":
                    raise ValueError(f"Invalid calibration row: {key}")
                target[key] = item
            files[str(path.resolve())] = digest(path)
        if not probes or probes.keys() != baselines.keys():
            raise ValueError("Calibration evidence and baselines have different originals")
        for key, item in probes.items():
            baseline = baselines[key]
            if (any(item[name] != baseline[name] for name in MEDIA_ID) or key in combined
                    or item["sha256"] in media_hashes or item["transcript_sha256"] != EMPTY_HASH):
                raise ValueError(f"Unpaired, repeated or text-bearing calibration sample: {key}")
            old_light = baseline["light"]
            raw = item["av"]
            if (old_light["label"] != raw["label"] or old_light["status"] != raw["status"]
                    or set(old_light["used_modalities"]) != set(raw["used_modalities"])):
                raise ValueError(f"No-text Stage 2 parity failed for the calibration capture: {key}")
            for label, value in (old_light.get("scores") or {}).items():
                if abs(value - raw["scores"][label]) > 1e-6:
                    raise ValueError(f"Archived joint probabilities differ: {key}")
            combined[key] = (baseline, item)
            media_hashes.add(item["sha256"])
    return combined, files


def fit_model(features, outcome):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    # Preserve evidence direction even on the relatively few eligible calibration cases.
    likelihood_prior = np.log((y.sum() + 0.5) / (len(y) - y.sum() + 0.5))
    if not len(y) or len(np.unique(y)) < 2:
        return np.zeros(len(review.FEATURES)), float(likelihood_prior)

    def objective(theta):
        w, intercept = theta[:-1], theta[-1]
        logits = x @ w + intercept
        error = expit(logits) - y
        loss = (np.logaddexp(0.0, logits) - y * logits).sum() + RIDGE / 2 * np.dot(w, w)
        return float(loss), np.r_[x.T @ error + RIDGE * w, error.sum()]

    fit = minimize(objective, np.r_[np.zeros(x.shape[1]), likelihood_prior], jac=True,
                   bounds=[(0, None)] * x.shape[1] + [(None, None)], method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Monotone calibration failed: {fit.message}")
    return fit.x[:-1], float(fit.x[-1])


def cross_validate(examples):
    if len({item["source"] for item in examples}) < 5:
        raise ValueError("Require five independent calibration sources for grouped predictions")
    x = np.asarray([item["features"] for item in examples])
    outcomes = np.asarray([item["gain"] for item in examples])
    groups = np.asarray([item["source"] for item in examples])
    out = np.empty(len(examples))
    for train, held in GroupKFold(n_splits=5).split(x, groups=groups):
        informative = train[outcomes[train] != 0]
        coef, intercept = fit_model(x[informative], outcomes[informative] > 0)
        out[held] = expit(x[held] @ coef + intercept)
    return out


def summarize(examples, predictions, threshold):
    chosen = [case for case, score in zip(examples, predictions, strict=True) if score > threshold]
    by_source = defaultdict(int)
    by_truth = Counter()
    for item in chosen:
        by_source[item["source"]] += item["gain"]
        by_truth[item["truth"], item["gain"]] += 1
    corrected = sum(item["gain"] == 1 for item in chosen)
    broken = sum(item["gain"] == -1 for item in chosen)
    net = corrected - broken
    return {"threshold": threshold, "changed": len(chosen), "sources": len(by_source), "corrected": corrected,
            "broken": broken, "net_correct": net,
            "breaks_by_class": {name: by_truth[name, -1] for name in ("negative", "positive")},
            "worst_loo_source_net": net - max(by_source.values(), default=0),
            "eligible": threshold >= .50 and corrected >= 2 and broken == 0 and net - max(by_source.values(), default=0) > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", nargs=2, action="append", required=True, type=Path, metavar=("PROBES", "BASELINE"))
    parser.add_argument("--policy", required=True, type=Path)
    args = parser.parse_args()
    if args.policy.exists():
        parser.error("Policy is already locked")
    data, files = collect(args.calibration)
    examples = []
    rejected = Counter()
    for baseline, evidence in data.values():
        feature, reason = review.rescue_features(baseline["guarded"], evidence)
        if feature is None:
            rejected[reason] += 1
            continue
        label, truth = baseline["guarded"]["label"], baseline["truth"]
        examples.append({"features": feature, "truth": truth, "source": f"{baseline['dataset']}/{baseline['source']}",
                         "gain": int(truth == "neutral") - int(truth == label)})
    grouped_prediction = cross_validate(examples)
    trials = [summarize(examples, grouped_prediction, threshold) for threshold in TRIAL_THRESHOLDS]
    supported = [item for item in trials if item["eligible"]]
    active = [item for item in trials if item["changed"]]
    def rank(item):
        return item["net_correct"], -item["broken"], item["corrected"], item["threshold"]

    selected = max(supported or active, key=rank, default=None)
    informative = [item for item in examples if item["gain"]]
    coeff, intercept = fit_model([item["features"] for item in informative], [item["gain"] == 1 for item in informative])
    profile = {"version": review.VERSION, "feature_names": review.FEATURES, "code_sha256": digest(Path(review.__file__)),
               "fit_code_sha256": digest(Path(__file__)), "coefficients": coeff.tolist(), "intercept": intercept,
               "probability_threshold": selected["threshold"] if selected else None,
               "decision": "qualified_calibration" if supported else "exploratory_failed_calibration" if active else "disabled_no_calibration_changes",
               "calibration_sha256": sorted({baseline["sha256"] for baseline, _ in data.values()}),
               "calibration_sources": sorted({(baseline["dataset"], baseline["source"]) for baseline, _ in data.values()}),
               "calibration_inputs_sha256": files, "eligible_rescue_examples": len(examples), "unusable_counts": dict(rejected),
               "eligible_gain_histogram": dict(Counter(item["gain"] for item in examples)),
               "fit_ridge": RIDGE, "selected_cross_validated_trial": selected, "cross_validated_trials": trials}
    review.validate_policy(profile)
    write_atomic(args.policy, profile)
    print(json.dumps({key: profile[key] for key in ("decision", "eligible_rescue_examples", "eligible_gain_histogram",
                                                  "coefficients", "probability_threshold", "selected_cross_validated_trial")}),
          flush=True)


if __name__ == "__main__":
    main()
