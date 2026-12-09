"""Fit separate annotated text/visual heads, then learn a guarded no-audio residual."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from emotion_assistant import text_visual_repair as repair
from emotion_assistant.light_mer_legacy_fusion import LABELS
from scripts.evaluate_modal_contribution import MEDIA_ID, MEASURES, _values, digest, identity, rows, write_atomic


ANNOTATION_COLUMNS = {"text": "label_T", "visual": "label_V"}
RESIDUAL_PENALTY = 4.0
POSITIVE_RETENTION_WEIGHT = 2.0


def unique_rows(path):
    data = rows(path)
    result = {identity(item): item for item in data}
    if not result or len(data) != len(result) or len({item["sha256"] for item in data}) != len(result):
        raise ValueError(f"Empty or repeated originals in {path}")
    return result


def from_development(baseline_paths, evidence_path):
    observations = unique_rows(evidence_path)
    guarded = {}
    for path in baseline_paths:
        for item in rows(path):
            key = identity(item)
            if (item["condition"] != "no_audio" or key in guarded
                    or item["split"] not in {"valid", "dev", "development", "validation"}):
                raise ValueError(f"Unexpected guarded development row {key}")
            guarded[key] = item
    if observations.keys() != guarded.keys():
        raise ValueError("The frozen transcript-and-frame development roster differs from the old baseline")
    joined = []
    for key, evidence in observations.items():
        original = guarded[key]
        fingerprints = {original[field] for field in ("reference_sha256", "transcript_sha256") if original.get(field)}
        if (any(original[field] != evidence[field] for field in MEDIA_ID)
                or fingerprints != {evidence["transcript_sha256"]}):
            raise ValueError(f"Transcript or original provenance differs at {key}")
        joined.append({"evidence": evidence, "baseline": original["guarded"]})
    return joined


def modality_annotations(path, training):
    with path.open(encoding="utf-8-sig", newline="") as source:
        meta = {f"{row['video_id']}/{row['clip_id']}": row for row in csv.DictReader(source)}
    targets = {}
    for key, row in training.items():
        annotation = meta[row["id"]]
        if (row["dataset"] != "chsims" or row["split"] != "train" or annotation["mode"] != "train"
                or annotation["annotation"].strip().lower() != row["truth"]
                or hashlib.sha256(annotation["text"].strip().encode("utf-8")).hexdigest() != row["transcript_sha256"]):
            raise ValueError(f"Expected authentic CH-SIMS v2 training annotation and reference: {key}")
        signed = {name: float(annotation[column]) for name, column in ANNOTATION_COLUMNS.items()}
        if not all(np.isfinite(value) and -1 <= value <= 1 for value in signed.values()):
            raise ValueError(f"Invalid author modality labels: {key}")
        targets[key] = {name: LABELS[1 + int(np.sign(value))] for name, value in signed.items()}
    return targets


def fit_heads(training, targets):
    heads = {}
    for name, width in repair.EVIDENCE_DIM.items():
        retained = [(row, targets[key][name]) for key, row in training.items()
                    if row.get(name) is not None and (name != "visual" or row["visual_quality"] > 0)]
        features = np.asarray([row[name] for row, _ in retained], dtype=np.float64)
        labels = [label for _, label in retained]
        if (features.shape != (len(retained), width) or not np.isfinite(features).all()
                or set(labels) != set(LABELS)):
            raise ValueError(f"Missing or invalid unimodal training evidence: {name}")
        weights = [float(row["visual_quality"]) if name == "visual" else 1.0 for row, _ in retained]
        mean = features.mean(axis=0)
        raw_scale = features.std(axis=0)
        scale = np.where(raw_scale > 1e-6, raw_scale, 1.0)
        model = LogisticRegression(C=0.2, class_weight="balanced", max_iter=500)
        model.fit(np.clip((features - mean) / scale, -6, 6), labels, sample_weight=weights)
        if tuple(model.classes_) != LABELS:
            raise ValueError("Unexpected unimodal model label order")
        heads[name] = {"mean": mean.tolist(), "scale": scale.tolist(), "weight": model.coef_.tolist(),
                       "bias": model.intercept_.tolist(), "labels": dict(Counter(labels)), "n": len(labels)}
    return heads


def fit_residual(evidence_heads, development, arm):
    designs, offsets, y, weights = [], [], [], []
    for item in development:
        evidence, baseline = item["evidence"], item["baseline"]
        offset = repair.anchor_logits(baseline)
        text = evidence_heads.scores("text", evidence)
        if offset is None or text is None or baseline["label"] == "neutral":
            continue
        visual = evidence_heads.scores("visual", evidence) if arm == "text_visual" else None
        designs.append(repair.residual_features(text, visual, evidence["visual_quality"], arm))
        offsets.append(offset)
        y.append(LABELS.index(evidence["truth"]))
        weights.append(POSITIVE_RETENTION_WEIGHT if evidence["truth"] == baseline["label"] == "positive" else 1.0)
    if not designs:
        raise ValueError("No guarded polar predictions with fixed transcript in development")
    design = np.stack(designs)
    offset = np.stack(offsets)
    weights = np.asarray(weights)
    target = np.eye(len(LABELS))[y]

    def likelihood(flat):
        coefficients = flat.reshape(design.shape[1], len(LABELS))
        logits = offset + design @ coefficients
        log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
        cost = -np.sum(weights[:, None] * target * log_prob) + 0.5 * RESIDUAL_PENALTY * np.sum(coefficients ** 2)
        derivative = design.T @ ((np.exp(log_prob) - target) * weights[:, None]) + RESIDUAL_PENALTY * coefficients
        return float(cost), derivative.ravel()

    result = minimize(likelihood, np.zeros(design.shape[1] * len(LABELS)), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Could not fit a finite residual: {result.message}")
    return result.x.reshape(design.shape[1], len(LABELS)).tolist()


def grouped_development(heads, development):
    strata = [f"{row['evidence']['dataset']}/{row['evidence']['truth']}" for row in development]
    sources = [f"{row['evidence']['dataset']}/{row['evidence']['source']}" for row in development]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261205)
    output = []
    for train, validation in splitter.split(np.zeros(len(development)), strata, sources):
        evidence_heads = repair.EvidenceHeads(heads)
        fit = [development[i] for i in train]
        model = repair.TextVisualRepair({"version": repair.VERSION, "heads": heads,
                                        "residual": {arm: fit_residual(evidence_heads, fit, arm) for arm in repair.ARMS}})
        for index in validation:
            observation = development[index]
            evidence, baseline = observation["evidence"], observation["baseline"]
            predictions = {arm: model.predict("no_audio", baseline, evidence, arm) for arm in repair.ARMS}
            output.append((evidence["dataset"], evidence["truth"], baseline["label"], predictions))

    def summary(selected):
        names = ("old_guarded", *repair.ARMS)
        confusion = np.zeros((len(names), len(LABELS), len(LABELS) + 1), dtype=int)
        changes = {arm: Counter() for arm in repair.ARMS}
        for _, truth, base, predictions in selected:
            for i, label in enumerate([base, *(predictions[arm]["label"] for arm in repair.ARMS)]):
                confusion[i, LABELS.index(truth), LABELS.index(label) if label in LABELS else 3] += 1
            for arm, item in predictions.items():
                label = item["label"]
                if label != base:
                    changes[arm]["changed"] += 1
                    changes[arm]["corrected"] += label == truth
                    changes[arm]["broken"] += base == truth
        values = {name: dict(zip(MEASURES, value.tolist(), strict=True))
                  for name, value in zip(names, _values(confusion), strict=True)}
        return {"n": len(selected), "arms": values, "changes": changes}

    return {"all": summary(output), **{dataset: summary([row for row in output if row[0] == dataset])
                                      for dataset in sorted({row[0] for row in output})}}


def provenance(records):
    sources, media = set(), set()
    for row in records:
        sources.add((row["dataset"], row["source"]))
        media.add(row["sha256"])
    return sources, media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--development-evidence", type=Path, required=True)
    parser.add_argument("--development-baseline", type=Path, action="append", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    if args.profile.exists():
        parser.error("The experiment profile is already locked")
    train = unique_rows(args.training)
    dev = from_development(args.development_baseline, args.development_evidence)
    train_sources, train_media = provenance(train.values())
    dev_sources, dev_media = provenance(item["evidence"] for item in dev)
    if train_sources & dev_sources or train_media & dev_media:
        raise ValueError("Unimodal training and residual development sources must be disjoint")
    heads = fit_heads(train, modality_annotations(args.metadata, train))
    diagnostics = grouped_development(heads, dev)
    model = repair.EvidenceHeads(heads)
    status = {name: {key: sum(item["evidence"][key] is not None for item in dev if item["evidence"]["dataset"] == name)
                     for key in repair.EVIDENCE_DIM} for name in ("chsims", "cmma")}
    profile = {"version": repair.VERSION, "heads": heads, "development_oof": diagnostics, "development_evidence": status,
               "residual": {arm: fit_residual(model, dev, arm) for arm in repair.ARMS},
               "training_sources": sorted(train_sources), "training_sha256": sorted(train_media),
               "development_sources": sorted(dev_sources), "development_sha256": sorted(dev_media),
               "code_sha256": digest(Path(repair.__file__)), "fit_sha256": digest(Path(__file__)),
               "inputs": {str(path.resolve()): digest(path) for path in (args.training, args.metadata,
                          args.development_evidence, *args.development_baseline)}}
    write_atomic(args.profile, profile)
    print(json.dumps({"training_per_view": {name: fitted["n"] for name, fitted in heads.items()},
                      "cross_validated_development": diagnostics, "development_evidence": status}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()
