"""Lock an audio-masked Light-MER review policy using CMMA development clips."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from emotion_assistant import light_mer_no_audio_review
from emotion_assistant.light_mer_modal_contribution import BLOCKS, LABELS, ModalContributionHead
from emotion_assistant.light_mer_no_audio_review import DIRECTIONS, VERSION, review_prediction
from scripts.evaluate_modal_contribution import MEDIA_ID, MEASURES, _values, digest, fit_sources, identity, read_features, rows, write_atomic


MARGINS = (0.0, 0.05, 0.10, 0.20)


def collect(folder, baseline_path, model):
    feature_rows = rows(folder / "index.jsonl")
    captured = {identity(item): item for item in feature_rows}
    if len(captured) != len(feature_rows):
        raise ValueError(f"Repeated development captures: {folder}")
    observed = []
    seen = set()
    for baseline in rows(baseline_path):
        key = identity(baseline)
        if baseline["condition"] != "no_audio" or baseline["split"] not in {"dev", "valid", "validation", "development"}:
            raise ValueError(f"Expected only audio-masked development rows: {key}")
        if key in seen or any(captured[key][field] != baseline[field] for field in MEDIA_ID):
            raise ValueError(f"Unpaired or duplicate audio-masked development row: {key}")
        seen.add(key)
        item = captured[key]
        view = item["views"]["no_audio"]
        if (view["transcript_sha256"] != baseline["reference_sha256"]
                or set(view["observed_modalities"]) != set(baseline["light"]["used_modalities"])
                or view["label"] != baseline["light"]["label"]):
            raise ValueError(f"Archived Light-MER evidence differs from captured development evidence: {key}")
        raw = read_features(folder, item)
        features = {name: raw["no_audio__" + name] for name in BLOCKS if "no_audio__" + name in raw}
        fields = {field: baseline[field] for field in MEDIA_ID}
        observed.append({**fields, "guarded": baseline["guarded"],
                         "auxiliary": model.predict(features, view["observed_modalities"])})
    return observed


def grouped(observations, policy):
    sources = defaultdict(lambda: np.zeros((2, len(LABELS), len(LABELS) + 1), dtype=np.int64))
    audit = Counter()
    change_sources = set()
    for item in observations:
        source = (item["dataset"], item["source"])
        baseline = item["guarded"]["label"]
        result = review_prediction("no_audio", item["guarded"], item["auxiliary"], policy)
        prediction = result["label"]
        audit[result["reason"]] += 1
        for index, label in enumerate((baseline, prediction)):
            sources[source][index, LABELS.index(item["truth"]), LABELS.index(label) if label in LABELS else 3] += 1
        if prediction != baseline:
            change_sources.add(source)
            audit["corrected"] += prediction == item["truth"]
            audit["broken"] += baseline == item["truth"]
    stats = np.stack(list(sources.values()))
    total = stats.sum(axis=0)
    before, after = _values(total)
    if len(stats) > 1:
        leave_one = _values(total - stats)
        deltas = leave_one[:, 1] - leave_one[:, 0]
        worst = np.min(deltas[:, :2], axis=0).tolist()
    else:
        worst = [None, None]
    return {"n": len(observations), "sources": len(stats), "changed_sources": len(change_sources),
            "counts": dict(audit), "before": dict(zip(MEASURES, before.tolist(), strict=True)),
            "after": dict(zip(MEASURES, after.tolist(), strict=True)),
            "gain": dict(zip(MEASURES, (after - before).tolist(), strict=True)),
            "worst_leave_one_source_out_accuracy_and_f1_gain": worst}


def fit(observed):
    if len({identity(item) for item in observed}) != len(observed):
        raise ValueError("Duplicate threshold-development clip")
    if {item["dataset"] for item in observed} != {"cmma"} or {item["truth"] for item in observed} != set(LABELS):
        raise ValueError("Threshold fitting requires CMMA development data with all three labels")
    scores = []
    for direction in DIRECTIONS:
        for margin in MARGINS:
            policy = {"version": VERSION, "direction": direction, "min_net_margin": margin}
            stats = grouped(observed, policy)
            gain = stats["gain"]
            worst = stats["worst_leave_one_source_out_accuracy_and_f1_gain"]
            support = (stats["changed_sources"] >= 3 and gain["accuracy"] > 0 and gain["macro_f1"] > 0
                       and gain["positive_recall"] >= 0 and gain["neutral_recall"] >= 0
                       and all(difference is not None and difference >= -1e-12 for difference in worst))
            scores.append({"rule": policy, "eligible": support, **stats})
    def rank(row):
        return (row["gain"]["macro_f1"], row["gain"]["accuracy"], row["gain"]["neutral_recall"],
                -row["counts"].get("revised", 0), row["rule"]["min_net_margin"])

    best = max((row for row in scores if row["eligible"]), default=None, key=rank)
    if best is not None:
        return best["rule"], scores, "passed_development"
    # Freeze a measurable research arm even when no deployment candidate passes development.
    exploration = max((row for row in scores if row["counts"].get("revised", 0)), default=None, key=rank)
    if exploration is not None:
        return exploration["rule"], scores, "exploratory_failed_development"
    return {"version": VERSION, "direction": "neutral_only", "min_net_margin": None}, scores, "disabled_no_revisions"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", nargs=2, action="append", required=True, metavar=("CAPTURE", "BASELINE"))
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    args = parser.parse_args()
    if args.policy.exists():
        parser.error("the policy is already locked; use a new path for a separate experiment")
    profile = json.loads(args.profile.read_bytes())
    model = ModalContributionHead(profile)
    fit_groups, fit_media = fit_sources(profile)
    observed = []
    files = {}
    for folder, baseline in args.development:
        folder, baseline = Path(folder), Path(baseline)
        observed.extend(collect(folder, baseline, model))
        for path in (folder / "index.jsonl", baseline):
            files[str(path.resolve())] = digest(path)
    sources = {(item["dataset"], item["source"]) for item in observed}
    media = {item["sha256"] for item in observed}
    if sources & fit_groups or media & fit_media or len(media) != len(observed):
        raise ValueError("Threshold development overlaps model fits, early stopping or repeats original clips")
    selected, candidates, decision = fit(observed)
    result = {**selected, "profile_sha256": digest(args.profile), "development_sources": sorted(sources),
              "development_sha256": sorted(media), "development_files": files,
              "fit_code_sha256": digest(Path(__file__)), "gate_code_sha256": digest(Path(light_mer_no_audio_review.__file__)),
              "decision": decision,
              "selected_development": grouped(observed, selected), "candidates": candidates}
    write_atomic(args.policy, result)
    print(json.dumps({key: result[key] for key in ("decision", "direction", "min_net_margin", "selected_development")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
