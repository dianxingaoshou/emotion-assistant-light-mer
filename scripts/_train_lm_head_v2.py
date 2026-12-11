"""Standalone LM head re-trainer for head-v2.json.

Replicates train_head.py logic with corrected import paths. No exec_module wrapping.

Run from project root:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_train_lm_head_v2.py
"""
import argparse, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT    = Path(__file__).resolve().parent.parent
STUDY   = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
RELEASE = ROOT / ".runtime/publish/qwen-review-guard-release"

# RELEASE must be first so its emotion_assistant shadows the local package
sys.path.insert(0, str(RELEASE))
sys.path.insert(1, str(ROOT))

from emotion_assistant.light_mer_head import (
    FEATURE_BLOCKS, HEAD_VERSION, LABELS, design_vector, predict_head,
)
from scripts.desktop_light_mer_runtime import STAGE_SHA256

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
HIDDEN     = {"complete": None, "no_visual": "visual", "no_audio": "audio", "no_text": "text"}
C_VALUES   = (.002, .01, .05, .25)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_split(path):
    rows, identities = [], set()
    clips = {}
    with Path(path).open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            identity = row["dataset"], row["id"], row["condition"]
            loc = f"{path}:{lineno}"
            if row.get("split") in ("test", "holdout"):
                raise ValueError(f"Holdout row supplied to head training: {loc}")
            if (identity in identities or row["condition"] not in CONDITIONS
                    or row["truth"] not in LABELS
                    or not isinstance(row["source"], str) or not row["source"].strip()):
                raise ValueError(f"Invalid or duplicate head training record: {loc}")
            baseline = row["baseline"]
            features = baseline.get("head_features", row.get("head_features")) or {}
            if not isinstance(features, dict) or not features.keys() <= set(FEATURE_BLOCKS):
                raise ValueError(f"Unexpected frozen features: {loc}")
            for name, vector in features.items():
                vals = np.asarray(vector, dtype=np.float64)
                if vals.ndim != 1 or not vals.size or not np.isfinite(vals).all():
                    raise ValueError(f"Invalid {name} feature vector: {loc}")
            evidence = set(baseline.get("used_modalities", baseline.get("evidence", ())))
            observed = set(features) - {"fused"}
            if HIDDEN[row["condition"]] in features or observed - evidence:
                raise ValueError(f"Frozen features include unavailable evidence: {loc}")
            case = clips.setdefault(identity[:2], (row["source"], row["truth"], set()))
            if case[:2] != (row["source"], row["truth"]):
                raise ValueError(f"Paired conditions disagree on source or truth: {loc}")
            case[2].add(row["condition"])
            identities.add(identity)
            rows.append({**row, "features": features})
    if not rows or {r["truth"] for r in rows} != set(LABELS):
        raise ValueError(f"Expected all three labels in {path}")
    if any(c[2] != set(CONDITIONS) for c in clips.values()):
        raise ValueError("Expected four paired conditions per clip")
    return rows


def train_statistics(rows):
    out = {}
    for block in FEATURE_BLOCKS:
        obs = [r["features"][block] for r in rows if block in r["features"]]
        if obs:
            arr = np.asarray(obs, dtype=np.float64)
            center, scale = arr.mean(0), arr.std(0)
            out[block] = {"mean": center.tolist(),
                          "scale": np.where(scale >= 1e-6, scale, 1.).tolist()}
    return out


def design(rows, blocks, statistics):
    indices, vectors = [], []
    for i, row in enumerate(rows):
        if any(b in row["features"] for b in blocks):
            indices.append(i)
            vectors.append(design_vector(row["features"], blocks, statistics))
    width = sum(len(statistics[b]["mean"]) + 1 for b in blocks)
    return indices, np.asarray(vectors, dtype=np.float64).reshape((-1, width))


def complete_targets(rows):
    targets = {}
    for row in rows:
        bl = row["baseline"]
        sc = bl.get("scores")
        if row["condition"] != "complete" or bl.get("label") != row["truth"] or not sc:
            continue
        p = np.asarray([sc[lb] for lb in LABELS], dtype=np.float64)
        if np.isfinite(p).all() and (p >= 0).all() and p.sum() > 0:
            targets[row["dataset"], row["id"]] = p / p.sum()
    return targets


def training_batch(vectors, indices, rows, anchors, consistency):
    clips  = [(rows[i]["dataset"], rows[i]["truth"], rows[i]["source"], rows[i]["id"])
              for i in indices]
    labels = [lb for _, lb, _, _ in clips]
    mc     = Counter(clips)
    ds_lbs = defaultdict(set); sources = defaultdict(set); sc_clips = defaultdict(set)
    for ds, lb, src, clip in mc:
        ds_lbs[ds].add(lb); sources[ds, lb].add(src); sc_clips[ds, lb, src].add(clip)
    class_mass = {ds: {lb: len(labels) / (len(ds_lbs) * len(inc))
                       for lb in sorted(inc)}
                  for ds, inc in sorted(ds_lbs.items())}
    weights = [class_mass[ds][lb] / (len(sources[ds, lb])
               * len(sc_clips[ds, lb, src]) * mc[ds, lb, src, clip])
               for ds, lb, src, clip in clips]
    if not consistency:
        return vectors, labels, weights, class_mass, 0
    ev, el, ew = [], [], []
    anchored = 0
    for pos, idx in enumerate(indices):
        row = rows[idx]
        tgt = anchors.get((row["dataset"], row["id"]))
        if row["condition"] == "complete" or tgt is None:
            continue
        anchored += 1
        for lb, prob in zip(LABELS, tgt, strict=True):
            if prob > 0:
                ev.append(vectors[pos]); el.append(lb); ew.append(consistency * weights[pos] * prob)
    if not ev:
        return vectors, labels, weights, class_mass, 0
    return (np.concatenate((vectors, np.asarray(ev)), axis=0),
            labels + el, weights + ew, class_mass, anchored)


def _metrics(rows, predictions):
    groups = defaultdict(list)
    for row, pred in zip(rows, predictions, strict=True):
        groups[row["dataset"], row["condition"]].append((row["truth"], pred))
    cells = {}
    for (ds, cond), pairs in sorted(groups.items()):
        tot  = Counter(t for t, _ in pairs)
        prop = Counter(p for _, p in pairs)
        corr = Counter(t for t, p in pairs if t == p)
        f1   = [2*corr[lb]/(tot[lb]+prop[lb]) if tot[lb]+prop[lb] else 0 for lb in LABELS]
        recs = [corr[lb]/tot[lb] for lb in LABELS if tot[lb]]
        cells[f"{ds}/{cond}"] = {
            "length": len(pairs),
            "accuracy": sum(corr.values()) / len(pairs),
            "balanced_accuracy": sum(recs) / len(recs),
            "macro_f1": sum(f1) / len(LABELS),
            "neutral_recall": corr["neutral"]/tot["neutral"] if tot["neutral"] else None,
            "head_unavailable": prop[None],
        }
    names = ("macro_f1", "balanced_accuracy", "accuracy")
    return {"cell_mean": {m: sum(c[m] for c in cells.values()) / len(cells) for m in names},
            "conditions": cells}


def fit(train, dev, consistency_grid):
    train_src = {(r["dataset"], r["source"]) for r in train}
    dev_src   = {(r["dataset"], r["source"]) for r in dev}
    if overlap := train_src & dev_src:
        raise ValueError(f"Train/dev share sources: {sorted(overlap)[:3]}")
    statistics = train_statistics(train)
    all_blocks = tuple(b for b in FEATURE_BLOCKS if b in statistics)
    settings = {
        "all":      all_blocks,
        "unimodal": tuple(b for b in all_blocks if b != "fused"),
        "joint":    tuple(b for b in all_blocks if b == "fused"),
    }
    choices, winner, rank, sel_preds = [], None, None, None
    anchors = complete_targets(train)
    bl_labels = [r["baseline"].get("label") for r in dev]
    distinct = set()
    with threadpool_limits(limits=2):
        for arch, blocks in settings.items():
            if not blocks or blocks in distinct:
                continue
            distinct.add(blocks)
            tr_idx, x_tr = design(train, blocks, statistics)
            if {train[i]["truth"] for i in tr_idx} != set(LABELS):
                continue
            dv_idx, x_dv = design(dev, blocks, statistics)
            for cw in (consistency_grid if arch == "all" and anchors else (0.,)):
                xb, yb, wb, cmt, n_anch = training_batch(x_tr, tr_idx, train, anchors, cw)
                for strength in C_VALUES:
                    clf = LogisticRegression(C=strength, solver="lbfgs",
                                             max_iter=350, tol=1e-5)
                    clf.fit(xb, yb, sample_weight=wb)
                    if tuple(clf.classes_) != LABELS or len(clf.coef_) != len(LABELS):
                        raise ValueError("Unexpected class order")
                    preds = [None] * len(dev)
                    if dv_idx:
                        for idx, pred in zip(dv_idx, clf.predict(x_dv).tolist(), strict=True):
                            preds[idx] = pred
                    scores = _metrics(dev, preds)
                    nparams = clf.coef_.size + clf.intercept_.size
                    summary = {"architecture": arch, "blocks": list(blocks),
                               "C": strength, "consistency_weight": cw,
                               "anchored_missing_conditions": n_anch,
                               "parameters": int(nparams), "dev": scores}
                    choices.append(summary)
                    avg = scores["cell_mean"]
                    cand = (avg["macro_f1"], avg["balanced_accuracy"], avg["accuracy"],
                            -nparams, -cw, -strength)
                    if rank is None or cand > rank:
                        rank = cand; sel_preds = preds
                        winner = {
                            "version": HEAD_VERSION, "model_sha256": STAGE_SHA256,
                            "labels": list(LABELS), "blocks": list(blocks),
                            "statistics": {b: statistics[b] for b in blocks},
                            "coefficients": clf.coef_.tolist(),
                            "intercepts": clf.intercept_.tolist(),
                            "input_dimension": xb.shape[1],
                            "class_weight_totals": cmt,
                            "sample_weighting": (
                                "equal mass by dataset, class within dataset, source within "
                                "dataset-class, then clip within source-class; clip mass shared "
                                "by its available condition rows"),
                            "selected": summary,
                        }
    if winner is None:
        raise ValueError("No feature combination contains training evidence for every class")
    check = [predict_head(r["features"], winner)["label"] for r in dev]
    if check != sel_preds:
        raise ValueError("Portable head does not reproduce fitted dev predictions")
    winner.update(
        training_conditions=len(train), development_conditions=len(dev),
        training_sources=len(train_src), development_sources=len(dev_src),
        baseline_on_development=_metrics(dev, bl_labels),
        selection_rule=("mean dev Macro-F1 over dataset-condition cells, balanced accuracy, "
                        "accuracy, fewer parameters, less consistency weight, stronger regularization"),
        development_candidates=choices,
    )
    return winner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=STUDY / "train-merged-clean.jsonl")
    parser.add_argument("--dev",   type=Path, default=STUDY / "dev-features.jsonl")
    parser.add_argument("--output",type=Path, default=STUDY / "head-v2.json")
    parser.add_argument("--no-consistency", action="store_true")
    args = parser.parse_args()

    print(f"Loading train: {args.train}", flush=True)
    train = load_split(args.train)
    print(f"Loading dev:   {args.dev}", flush=True)
    dev   = load_split(args.dev)
    print(f"train={len(train)} rows, dev={len(dev)} rows", flush=True)

    profile = fit(train, dev, (0.,) if args.no_consistency else (0., .2))
    profile["training_sha256"]    = digest(args.train)
    profile["development_sha256"] = digest(args.dev)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".part")
    tmp.write_text(json.dumps(profile, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(args.output)
    sel = profile["selected"]
    print(json.dumps(sel, ensure_ascii=False), flush=True)
    print(f"\nWritten: {args.output}", flush=True)


if __name__ == "__main__":
    main()
