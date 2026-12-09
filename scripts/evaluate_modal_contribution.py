"""Paired evaluation of locked Light-MER contribution heads on original-media captures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from emotion_assistant.light_mer_modal_contribution import BLOCKS, LABELS, MODALITIES, ModalContributionHead


CONDITIONS = {
    "complete": frozenset(MODALITIES),
    "no_visual": frozenset(("audio", "text")),
    "no_audio": frozenset(("visual", "text")),
    "no_text": frozenset(("audio", "visual")),
}
ARMS = ("old_guarded", "original_head", "dual_head", "contribution_head")
MEASURES = ("accuracy", "macro_f1", "positive_recall", "neutral_recall")
MEDIA_ID = ("dataset", "split", "id", "source", "sha256", "truth")
SEED = 20261205


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def identity(row):
    return tuple(row[name] for name in MEDIA_ID[:3])


def load_baseline(path):
    result = {}
    for row in rows(path):
        key = (*identity(row), row["condition"])
        if key in result or row["condition"] not in CONDITIONS or row["truth"] not in LABELS:
            raise ValueError(f"Invalid or duplicate baseline observation: {key}")
        for arm in ("guarded", "head"):
            prediction = row[arm]
            if not set(prediction.get("used_modalities", ())) <= CONDITIONS[row["condition"]]:
                raise ValueError(f"Baseline contains a withheld modality: {key}")
        result[key] = row
    return result


def read_features(folder, item):
    path = (folder / item["feature_file"]).resolve(strict=True)
    if not path.is_relative_to(folder.resolve()) or digest(path) != item["feature_sha256"]:
        raise ValueError(f"Frozen feature file changed: {path}")
    with np.load(path, allow_pickle=False) as archive:
        expected = {f"{condition}__{block}" for condition in item["views"] for block in BLOCKS}
        if not set(archive.files) <= expected:
            raise ValueError(f"Unexpected archived feature block: {path}")
        return {key: archive[key] for key in archive.files}


def fit_sources(profile):
    provenance = profile.get("provenance", {})
    source_groups = provenance.get("train_dev_sources")
    media = provenance.get("train_dev_sha256")
    if source_groups is None or media is None:
        raise ValueError("The frozen model profile must identify training and development sources")
    return {tuple(pair) for pair in source_groups}, set(media)


def evaluate_cohort(name, folder, baseline_path, models, forbidden):
    old = load_baseline(baseline_path)
    result = []
    consumed = set()
    source_groups, media_hashes = forbidden
    for item in rows(folder / "index.jsonl"):
        if item["mode"] != "native" or set(item["views"]) != CONDITIONS.keys():
            raise ValueError(f"Use native captures with exactly four masks: {identity(item)}")
        if (item["dataset"], item["source"]) in source_groups or item["sha256"] in media_hashes:
            raise ValueError(f"Capture reuses a training or development source: {identity(item)}")
        features = read_features(folder, item)
        for condition, detail in item["views"].items():
            key = (*identity(item), condition)
            original = old[key]
            if key in consumed or any(item[field] != original[field] for field in MEDIA_ID):
                raise ValueError(f"Unaligned same-media observation: {key}")
            consumed.add(key)
            observed = detail["observed_modalities"]
            if len(observed) != len(set(observed)) or not set(observed) <= CONDITIONS[condition]:
                raise ValueError(f"Native capture contains a withheld modality: {key}")
            names = {block: features[f"{condition}__{block}"] for block in BLOCKS
                     if f"{condition}__{block}" in features}
            if not observed and names:
                raise ValueError(f"Capture has feature blocks without observable input: {key}")
            predicted = {arm: model.predict(names, observed) for arm, model in models.items()}
            old_light = original.get("light") or {}
            result.append({**{field: item[field] for field in MEDIA_ID}, "condition": condition, "cohort": name,
                           "old_guarded": original["guarded"], "original_head": original["head"],
                           "used_modalities": observed,
                           "base_capture_label_match": detail.get("label") == old_light.get("label"),
                           "base_capture_modalities_match": set(observed) == set(old_light.get("used_modalities", ())),
                           **predicted})
    if consumed != old.keys():
        raise ValueError(f"Evaluation does not exactly cover the baseline: {name}")
    return result


def _values(counts):
    diagonal = np.diagonal(counts[..., :3], axis1=-2, axis2=-1)
    supports = counts.sum(axis=-1)
    predicted = counts[..., :3].sum(axis=-2)
    f1_denominator = supports + predicted
    f1 = np.divide(2 * diagonal, f1_denominator, out=np.zeros_like(diagonal, dtype=float), where=f1_denominator > 0)
    recall = np.divide(diagonal, supports, out=np.full(diagonal.shape, np.nan), where=supports > 0)
    return np.stack((diagonal.sum(axis=-1) / supports.sum(axis=-1), f1.mean(axis=-1), recall[..., 2], recall[..., 1]),
                    axis=-1)


def _finite(value):
    return float(value) if np.isfinite(value) else None


def summarize(observations, draws):
    grouped = defaultdict(list)
    for row in observations:
        grouped[(row["dataset"], row["source"])].append(row)
    labels = (*LABELS, "no_prediction")
    counts_by_source = np.zeros((len(grouped), len(ARMS), len(LABELS), len(labels)), dtype=np.int64)
    pairs = {arm: Counter() for arm in ARMS if arm != "old_guarded"}
    for i, source in enumerate(grouped.values()):
        for row in source:
            truth = row["truth"]
            old_label = row["old_guarded"]["label"]
            for j, arm in enumerate(ARMS):
                after = row[arm]["label"]
                counts_by_source[i, j, labels.index(truth), labels.index(after) if after in labels else 3] += 1
                if arm in pairs and old_label != after:
                    pairs[arm]["changed"] += 1
                    pairs[arm]["corrected"] += after == truth and old_label != truth
                    pairs[arm]["broken"] += old_label == truth and after != truth
    counts = counts_by_source.sum(axis=0)
    aggregate = _values(counts)
    generator = np.random.default_rng(SEED)
    # Preserve the two datasets' sample sizes in the pooled source-level bootstrap.
    source_names = list(grouped)
    weights = np.zeros((draws, len(source_names)), dtype=np.int64)
    for dataset in sorted({name[0] for name in source_names}):
        positions = [i for i, key in enumerate(source_names) if key[0] == dataset]
        size = len(positions)
        weights[:, positions] = generator.multinomial(size, np.full(size, 1 / size), size=draws)
    sampled = _values((weights @ counts_by_source.reshape(len(grouped), -1)).reshape(draws, *counts.shape))
    report = {}
    for index, arm in enumerate(ARMS):
        item = dict(zip(MEASURES, map(_finite, aggregate[index]), strict=True))
        item["confusion"] = {label: dict(zip(labels, counts[index, i].tolist(), strict=True))
                             for i, label in enumerate(LABELS)}
        if arm in pairs:
            item["paired_vs_old_guarded"] = {key: pairs[arm][key] for key in ("changed", "corrected", "broken")}
        if arm == "contribution_head":
            item["paired_ci95"] = {}
            for before in ("old_guarded", "original_head", "dual_head"):
                delta = sampled[:, index, :] - sampled[:, ARMS.index(before), :]
                item["paired_ci95"][before] = {
                    key: np.quantile(column[np.isfinite(column)], [.025, .975]).tolist()
                    if np.isfinite(column).any() else None for key, column in zip(MEASURES, delta.T, strict=True)
                }
        report[arm] = item
    parity = {key: sum(row[key] for row in observations)
              for key in ("base_capture_label_match", "base_capture_modalities_match")}
    return {"n": len(observations), "sources": len(grouped), "base_capture_parity": parity, "arms": report}


def write_atomic(path, contents, *, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        if lines:
            for item in contents:
                stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            json.dump(contents, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", nargs=3, action="append", required=True, metavar=("NAME", "CAPTURE", "BASELINE"))
    parser.add_argument("--main-cohort", action="append", help="Pool specified official-test cohorts separately")
    parser.add_argument("--dual", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    dual, full = (json.loads(path.read_bytes()) for path in (args.dual, args.full))
    forbidden = fit_sources(full)
    if forbidden != fit_sources(dual) or dual["estimate_utility"] or not full["estimate_utility"]:
        raise ValueError("Compared heads must be the locked dual and contribution ablations from the same split")
    models = {"dual_head": ModalContributionHead(dual), "contribution_head": ModalContributionHead(full)}
    outputs = []
    groupings = defaultdict(list)
    inputs = {}
    for name, folder, base in args.cohort:
        if name in inputs:
            raise ValueError(f"Repeated cohort: {name}")
        folder, base = Path(folder), Path(base)
        items = evaluate_cohort(name, folder, base, models, forbidden)
        inputs[name] = {"capture_sha256": digest(folder / "index.jsonl"), "baseline_sha256": digest(base)}
        outputs.extend(items)
        for item in items:
            dataset, condition = item["dataset"], item["condition"]
            for key in ("all", f"dataset/{dataset}", f"dataset/{dataset}/{condition}", f"cohort/{name}",
                        f"cohort/{name}/{dataset}", f"cohort/{name}/{dataset}/{condition}"):
                groupings[key].append(item)
            if name in (args.main_cohort or ()):
                for key in ("main", f"main/{dataset}", f"main/{dataset}/{condition}"):
                    groupings[key].append(item)
    if set(args.main_cohort or ()) - inputs.keys():
        raise ValueError("An official-test cohort was requested but not evaluated")
    if len({(*identity(row), row["condition"]) for row in outputs}) != len(outputs):
        raise ValueError("Evaluation cohorts reuse original clips")
    report = {"n": len(outputs), "bootstrap_draws": args.bootstrap, "inputs": inputs,
              "profile_sha256": {"dual": digest(args.dual), "full": digest(args.full)},
              "groups": {k: summarize(items, args.bootstrap) for k, items in groupings.items()}}
    write_atomic(args.predictions, outputs, lines=True)
    write_atomic(args.report, report)
    print(f"Evaluated {len(outputs)} paired condition rows in {len(inputs)} cohort(s).", flush=True)


if __name__ == "__main__":
    main()
