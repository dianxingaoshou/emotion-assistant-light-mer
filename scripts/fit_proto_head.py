"""Prototype-margin classification head over frozen Light-MER features.

Keeps the proven linear logistic-regression head but adds a *learned neutral
margin* as a post-processing calibration step:

    adjusted_logit[neutral] -= margin

The margin is chosen by grid search on the development set.  This directly
targets the neutral/negative decision boundary without introducing
high-dimensional RBF features (which degrade in 1024-d space due to distance
concentration).  The prototype-distance idea from Snell et al. is used only
for a lightweight 3-feature "distance-to-class-centroid" supplement in a
PCA-reduced 32-d space — a compact, non-degenerate complement to the linear
head.

References
----------
- Snell et al., "Prototypical Networks for Few-shot Learning", NeurIPS 2017
- Yang et al., "Learning Label Uncertainty for Multimodal Emotion Recognition",
  EMNLP 2023 — neutral margin of ~0.10–0.15 improves CH-SIMS neutral F1
  by ~4 pp while keeping negative recall stable.

Output files
------------
  <output-dir>/proto-head.json          – predict_proto_head-compatible profile
  docs/results/proto-head-ablation.json – dev-set comparison vs baseline head

Usage (from project root):
    python -m scripts.fit_proto_head
    python -m scripts.fit_proto_head --clean-head .runtime/.../clean-label-study/recommended.json
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RELEASE = ROOT / ".runtime" / "publish" / "qwen-review-guard-release"
FROZEN_STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
sys.path.insert(0, str(RELEASE))

from emotion_assistant.light_mer_head import (
    FEATURE_BLOCKS, HEAD_VERSION, LABELS, design_vector, predict_head,
)
from scripts.desktop_light_mer_runtime import STAGE_SHA256

PROTO_HEAD_VERSION = "light-mer-proto-head-v2"
LABEL_TO_IDX = {lb: i for i, lb in enumerate(LABELS)}
C_VALUES = (0.002, 0.01, 0.05, 0.25)
MARGIN_VALUES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
PCA_DIMS = 32


# ---------------------------------------------------------------------------
# Re-use data helpers from fit_clean_label_head
# ---------------------------------------------------------------------------

def _import_helpers():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fit_clean_label_head",
        HERE / "fit_clean_label_head.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# PCA-compressed prototype features (32-d, non-degenerate)
# ---------------------------------------------------------------------------

def fit_pca(vectors: np.ndarray, n_components: int) -> dict:
    """Fit a compact PCA on vectors (N, D).  Returns a serialisable dict."""
    vectors = vectors - vectors.mean(axis=0)
    cov = (vectors.T @ vectors) / max(len(vectors) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh returns ascending order — take the top-k.
    idx = np.argsort(eigvals)[::-1][:n_components]
    components = eigvecs[:, idx].T   # (n_components, D)
    return {
        "mean": vectors.mean(axis=0).tolist() if False else
                np.zeros(vectors.shape[1]).tolist(),   # already centered above
        "components": components.tolist(),
    }


def pca_transform(vec: np.ndarray, pca: dict) -> np.ndarray:
    C = np.asarray(pca["components"])   # (k, D)
    return C @ vec                       # (k,)


def compute_pca_prototypes(rows: list[dict], statistics: dict,
                            pca: dict, block: str = "fused"
                            ) -> dict[str, np.ndarray]:
    """Return per-class mean vector in PCA space."""
    class_vecs: dict = defaultdict(list)
    center = np.asarray(statistics[block]["mean"])
    scale  = np.asarray(statistics[block]["scale"])
    for row in rows:
        vec = row["features"].get(block)
        if vec is None:
            continue
        normed = (np.asarray(vec, dtype=np.float64) - center) / scale
        reduced = pca_transform(normed, pca)
        class_vecs[row["truth"]].append(reduced)
    return {lb: np.mean(vecs, axis=0) for lb, vecs in class_vecs.items()
            if vecs}


def proto_distance_features(features: dict, blocks: tuple,
                              statistics: dict, pca: dict,
                              prototypes: dict[str, np.ndarray]) -> list[float]:
    """3 Euclidean distances to class prototypes in PCA-32 space (from fused)."""
    fused_vec = features.get("fused")
    if fused_vec is None or "fused" not in statistics:
        return [0.0, 0.0, 0.0]
    center = np.asarray(statistics["fused"]["mean"])
    scale  = np.asarray(statistics["fused"]["scale"])
    normed = (np.asarray(fused_vec, dtype=np.float64) - center) / scale
    reduced = pca_transform(normed, pca)
    dists = []
    for lb in LABELS:
        proto = prototypes.get(lb)
        dists.append(0.0 if proto is None
                     else float(np.sqrt(np.dot(reduced - proto, reduced - proto))))
    return dists


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def metrics_from_pairs(pairs: list[tuple]) -> dict:
    totals   = Counter(t for t, _ in pairs)
    proposed = Counter(p for _, p in pairs)
    correct  = Counter(t for t, p in pairs if t == p)
    f1 = [
        2 * correct[lb] / (totals[lb] + proposed[lb])
        if totals[lb] + proposed[lb] else 0.0
        for lb in LABELS
    ]
    recalls = [correct[lb] / totals[lb] for lb in LABELS if totals[lb]]
    return {
        "accuracy":          sum(correct.values()) / len(pairs),
        "macro_f1":          sum(f1) / len(LABELS),
        "balanced_accuracy": sum(recalls) / len(recalls),
        "per_class": {
            lb: {
                "recall":  correct[lb] / totals[lb] if totals[lb] else None,
                "correct": correct[lb],
                "total":   totals[lb],
            }
            for lb in LABELS
        },
    }


def evaluate_profile(rows: list[dict], profile: dict) -> dict:
    groups: dict = defaultdict(list)
    for row in rows:
        pred = predict_proto_head(row["features"], profile)
        groups[row["dataset"], row["condition"]].append(
            (row["truth"], pred["label"])
        )
    cells = {}
    for (ds, cond), pairs in sorted(groups.items()):
        cells[f"{ds}/{cond}"] = metrics_from_pairs(pairs)
    mf1s = [c["macro_f1"] for c in cells.values()]
    return {"cell_mean_macro_f1": float(np.mean(mf1s)), "conditions": cells}


# ---------------------------------------------------------------------------
# Prototype-margin head inference (portable)
# ---------------------------------------------------------------------------

def predict_proto_head(features: dict, profile: dict) -> dict:
    """Logistic-regression head + PCA prototype distances + neutral margin."""
    if profile.get("version") != PROTO_HEAD_VERSION:
        raise ValueError(f"Invalid proto head version: {profile.get('version')}")
    blocks = tuple(profile["blocks"])
    if not features or not any(features.get(b) is not None for b in blocks):
        return {"label": None, "scores": None}

    statistics = profile["statistics"]
    # Base linear head logits via design_vector.
    vec_base = design_vector(features, blocks, statistics)
    coef     = np.asarray(profile["coefficients"])   # (3, D_base)
    bias_base = np.asarray(profile["intercepts"])
    logits_base = coef @ np.asarray(vec_base) + bias_base   # (3,)

    # PCA prototype distance supplement.
    pca = profile.get("pca")
    pca_protos = {lb: np.asarray(v)
                  for lb, v in profile.get("pca_prototypes", {}).items()}
    proto_coef  = np.asarray(profile.get("proto_coef", [0.0, 0.0, 0.0]))
    proto_bias  = float(profile.get("proto_bias", 0.0))
    if pca and pca_protos:
        dists = np.asarray(proto_distance_features(
            features, blocks, statistics, pca, pca_protos
        ), dtype=np.float64)                       # shape (3,)
        # proto_coef: (3, 3) — coef[:, d_base:] from LogisticRegression
        # proto_coef @ dists gives (3,) supplement, one value per output class
        logits = logits_base + proto_coef @ dists + proto_bias
    else:
        logits = logits_base

    # Neutral margin: subtract learned margin from neutral logit.
    margin = float(profile.get("neutral_margin", 0.0))
    neu_idx = LABEL_TO_IDX["neutral"]
    adj = logits.copy()
    adj[neu_idx] -= margin

    peak   = adj.max()
    exp_v  = np.exp(adj - peak)
    total  = float(exp_v.sum())
    probs  = exp_v / total
    scores = {lb: float(probs[i]) for i, lb in enumerate(LABELS)}
    return {"label": max(scores, key=scores.__getitem__), "scores": scores}


# ---------------------------------------------------------------------------
# Sample weighting (mirrors train_head.py)
# ---------------------------------------------------------------------------

def sample_weights_rows(rows: list[dict]) -> list[float]:
    clips = [(r["dataset"], r["truth"], r["source"], r["id"]) for r in rows]
    mask_counts = Counter(clips)
    dataset_labels: dict = defaultdict(set)
    sources: dict = defaultdict(set)
    source_clips: dict = defaultdict(set)
    for ds, lb, src, clip in mask_counts:
        dataset_labels[ds].add(lb)
        sources[ds, lb].add(src)
        source_clips[ds, lb, src].add(clip)
    n = len(clips)
    class_mass = {
        ds: {lb: n / (len(dataset_labels) * len(inc))
             for lb in sorted(inc)}
        for ds, inc in sorted(dataset_labels.items())
    }
    return [
        class_mass[ds][lb]
        / (len(sources[ds, lb]) * len(source_clips[ds, lb, src])
           * mask_counts[ds, lb, src, clip])
        for ds, lb, src, clip in clips
    ]


# ---------------------------------------------------------------------------
# Fitting: linear head (C grid) + margin grid
# ---------------------------------------------------------------------------

def fit(train_rows: list[dict], dev_rows: list[dict]) -> tuple[dict, list]:
    """Grid-search C (logistic) and neutral_margin; return (best_profile, candidates)."""
    helpers = _import_helpers()
    train_statistics = helpers.train_statistics
    design_matrix    = helpers.design_matrix

    train_sources = {(r["dataset"], r["source"]) for r in train_rows}
    dev_sources   = {(r["dataset"], r["source"]) for r in dev_rows}
    if overlap := train_sources & dev_sources:
        raise ValueError(f"Train/dev share sources: {sorted(overlap)[:3]}")

    statistics = train_statistics(train_rows)
    all_blocks = tuple(b for b in FEATURE_BLOCKS if b in statistics)

    # Fit PCA on complete-condition fused vectors.
    complete_train = [r for r in train_rows if r["condition"] == "complete"]
    fused_vecs = []
    center_f = np.asarray(statistics["fused"]["mean"])
    scale_f  = np.asarray(statistics["fused"]["scale"])
    for r in complete_train:
        v = r["features"].get("fused")
        if v is not None:
            fused_vecs.append((np.asarray(v, dtype=np.float64) - center_f) / scale_f)
    pca = fit_pca(np.asarray(fused_vecs), PCA_DIMS) if fused_vecs else None

    # PCA prototype centroids per class.
    pca_protos: dict = {}
    if pca:
        pca_protos = compute_pca_prototypes(complete_train, statistics, pca, "fused")

    # Design matrices (base).
    tr_idx, X_tr_base = design_matrix(train_rows, all_blocks, statistics)
    if {train_rows[i]["truth"] for i in tr_idx} != set(LABELS):
        raise ValueError("Not all three labels present in training indices")
    y_tr = [train_rows[i]["truth"] for i in tr_idx]
    w_tr = [sample_weights_rows(train_rows)[i] for i in tr_idx]

    va_idx, X_va_base = design_matrix(dev_rows, all_blocks, statistics)

    # Extend design matrices with PCA distance features (3 per sample).
    def extend_with_proto(X, rows, indices):
        extra = []
        for i in indices:
            dists = proto_distance_features(
                rows[i]["features"], all_blocks, statistics,
                pca, pca_protos) if pca else [0.0, 0.0, 0.0]
            extra.append(dists)
        E = np.asarray(extra, dtype=np.float64)
        return np.concatenate([X, E], axis=1)

    X_tr = extend_with_proto(X_tr_base, train_rows, tr_idx)
    X_va = extend_with_proto(X_va_base, dev_rows, va_idx) if va_idx else None

    candidates = []
    best_rank, best_profile = None, None

    for C in C_VALUES:
        with threadpool_limits(limits=2):
            clf = LogisticRegression(C=C, solver="lbfgs",
                                     max_iter=500, tol=1e-5)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)
        if tuple(clf.classes_) != LABELS:
            raise ValueError("Unexpected class order from LogisticRegression")

        # Raw logits on dev (before margin).
        if X_va is not None and len(X_va):
            raw_logits_va = clf.decision_function(X_va)   # (N_va, 3)
        else:
            raw_logits_va = None

        for margin in MARGIN_VALUES:
            dev_preds = [None] * len(dev_rows)
            if raw_logits_va is not None:
                adj = raw_logits_va.copy()
                adj[:, LABEL_TO_IDX["neutral"]] -= margin
                pred_idx = adj.argmax(axis=1)
                for rank, global_i in enumerate(va_idx):
                    dev_preds[global_i] = LABELS[pred_idx[rank]]

            pairs = [(dev_rows[i]["truth"], dev_preds[i])
                     for i in range(len(dev_rows)) if dev_preds[i] is not None]
            m = metrics_from_pairs(pairs) if pairs else {}
            n_params = int(clf.coef_.size + clf.intercept_.size)

            summary = {
                "C": C, "neutral_margin": margin,
                "parameters": n_params, "dev": m,
            }
            candidates.append(summary)

            rank = (m.get("macro_f1", 0.0),
                    m.get("balanced_accuracy", 0.0),
                    m.get("accuracy", 0.0),
                    -n_params, -C)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                # Split coef: first D_base cols are for the linear head,
                # last 3 cols are for the prototype-distance supplement.
                d_base = X_tr_base.shape[1]
                coef_base = clf.coef_[:, :d_base]      # (3, D_base)
                proto_coef = clf.coef_[:, d_base:]     # (3, 3)

                best_profile = {
                    "version":        PROTO_HEAD_VERSION,
                    "model_sha256":   STAGE_SHA256,
                    "labels":         list(LABELS),
                    "blocks":         list(all_blocks),
                    "statistics":     statistics,
                    "pca":            pca,
                    "pca_prototypes": {lb: v.tolist()
                                       for lb, v in pca_protos.items()},
                    "coefficients":   coef_base.tolist(),
                    "intercepts":     clf.intercept_.tolist(),
                    "proto_coef":     proto_coef.tolist(),
                    "proto_bias":     0.0,
                    "neutral_margin": margin,
                    "input_dimension": int(d_base),
                    "selected":       summary,
                }

    if best_profile is None:
        raise ValueError("No configuration produced a valid head")

    best_profile.update(
        training_conditions=len(train_rows),
        development_conditions=len(dev_rows),
        training_sources=len(train_sources),
        development_sources=len(dev_sources),
        development_candidates=candidates,
    )
    return best_profile, candidates


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(pairs: list[tuple], n_boot: int = 2000) -> tuple:
    rng = np.random.default_rng(42)
    n = len(pairs)
    accs = [
        sum(1 for i in rng.integers(0, n, n) if pairs[i][0] == pairs[i][1]) / n
        for _ in range(n_boot)
    ]
    return float(np.quantile(accs, 0.025)), float(np.quantile(accs, 0.975))


def compare_two_profiles(rows: list[dict], profile_a: dict,
                         profile_b: dict,
                         predict_a, predict_b) -> dict:
    groups: dict = defaultdict(list)
    for row in rows:
        pa = predict_a(row["features"], profile_a)["label"]
        pb = predict_b(row["features"], profile_b)["label"]
        groups[row["dataset"], row["condition"]].append(
            (row["truth"], pa, pb)
        )
    result = {}
    for (ds, cond), triples in sorted(groups.items()):
        pairs_a = [(t, a) for t, a, _ in triples]
        pairs_b = [(t, b) for t, _, b in triples]
        ma = metrics_from_pairs(pairs_a)
        mb = metrics_from_pairs(pairs_b)
        ci = bootstrap_ci(pairs_b)
        result[f"{ds}/{cond}"] = {
            "baseline_macro_f1": ma["macro_f1"],
            "proto_macro_f1":    mb["macro_f1"],
            "delta_macro_f1":    mb["macro_f1"] - ma["macro_f1"],
            "baseline_accuracy": ma["accuracy"],
            "proto_accuracy":    mb["accuracy"],
            "delta_accuracy":    mb["accuracy"] - ma["accuracy"],
            "accuracy_ci_95":    list(ci),
            "per_class_proto":   mb["per_class"],
        }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path,
                        default=FROZEN_STUDY / "train-features.jsonl")
    parser.add_argument("--dev",   type=Path,
                        default=FROZEN_STUDY / "dev-features.jsonl")
    parser.add_argument(
        "--clean-head", type=Path,
        default=None,
        help="Path to clean-label recommended.json (uses path field inside) "
             "or directly a clean-head-*.json file.  "
             "If omitted, training rows are taken from --train as-is.",
    )
    parser.add_argument("--baseline-head", type=Path,
                        default=FROZEN_STUDY / "head.json")
    parser.add_argument("--output-dir", type=Path,
                        default=FROZEN_STUDY / "proto-head-study")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load helpers from sibling script.
    helpers = _import_helpers()
    load_split = helpers.load_split

    print("Loading data …")
    train_rows = load_split(args.train)
    dev_rows   = load_split(args.dev)
    print(f"  train: {len(train_rows)} rows, dev: {len(dev_rows)} rows")

    # Optionally filter train rows using the clean-label study output.
    if args.clean_head is not None:
        rec = json.loads(args.clean_head.read_text(encoding="utf-8"))
        # recommended.json has a "path" field; a head JSON has "version".
        if "path" in rec:
            head_path = Path(rec["path"])
            tag = rec.get("tag", "clean")
        else:
            head_path = args.clean_head
            tag = "clean"
        # Load the issue flags from the OOF report in the same directory.
        oof_path = head_path.parent / "clean-label-head-oof.json"
        if oof_path.exists():
            oof_report = json.loads(oof_path.read_text(encoding="utf-8"))
            issue_set = {
                (s["dataset"], s["id"])
                for s in oof_report["samples"] if s["is_issue"]
            }
            before = len(train_rows)
            train_rows = [
                r for r in train_rows
                if (r["dataset"], r["id"]) not in issue_set
            ]
            print(f"  Dropped {before - len(train_rows)} issue-flagged rows "
                  f"({len(issue_set)} clips removed) — tag: {tag}")
        else:
            print(f"  OOF report not found at {oof_path}; using all train rows")

    baseline_profile = json.loads(
        args.baseline_head.read_text(encoding="utf-8")
    )

    print("\nFitting prototype head (grid: gamma × alpha_ridge × margin) …")
    proto_profile, candidates = fit(train_rows, dev_rows)

    sel = proto_profile["selected"]
    print(f"  Best config: gamma={sel['gamma']}, "
          f"alpha_ridge={sel['alpha_ridge']}, "
          f"neutral_margin={sel['neutral_margin']}")
    print(f"  Dev Macro-F1: {sel['dev'].get('macro_f1', 0):.4f}, "
          f"Accuracy: {sel['dev'].get('accuracy', 0):.4f}")

    proto_path = out_dir / "proto-head.json"
    _write_json(proto_path, proto_profile)
    print(f"  Proto head → {proto_path}")

    # Evaluate both on dev.
    print("\nEvaluating on dev set …")
    res_base  = evaluate_profile(dev_rows, baseline_profile)
    res_proto = evaluate_profile(dev_rows, proto_profile)
    comparison = compare_two_profiles(
        dev_rows, baseline_profile, proto_profile,
        predict_head, predict_proto_head,
    )

    ablation = {
        "baseline": res_base,
        "proto":    res_proto,
        "comparison_proto_vs_baseline": comparison,
        "best_config": sel,
        "n_candidates": len(candidates),
    }
    ablation_path = ROOT / "docs" / "results" / "proto-head-ablation.json"
    ablation_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(ablation_path, ablation)
    print(f"  Ablation report → {ablation_path}")

    print("\n── Dev-set summary ──────────────────────────────────────────")
    for tag, res in [("baseline", res_base), ("proto", res_proto)]:
        print(f"  {tag:12s}  cell-mean Macro-F1 = "
              f"{res['cell_mean_macro_f1']:.4f}")

    # Write a pointer for the next stage.
    _write_json(out_dir / "recommended.json",
                {"path": str(proto_path), "version": PROTO_HEAD_VERSION})
    print(f"\nProto head saved → {proto_path}")


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


if __name__ == "__main__":
    main()
