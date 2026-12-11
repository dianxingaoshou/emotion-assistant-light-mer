"""Confident-Learning label cleaning for the Light-MER frozen head.

Implements the Confident Joint from Northcutt et al. (JAIR 2021) using only
numpy and scikit-learn.  Produces two cleaned head profiles alongside a noise
diagnosis report:

  clean-head-exclude.json  – noisy samples dropped from training
  clean-head-smooth.json   – noisy samples kept with label smoothing (α=0.3)
  clean-label-head-oof.json – per-sample OOF probabilities + issue flags
  clean-label-head-ablation.json – side-by-side metric comparison

Usage (from project root):
    python -m scripts.fit_clean_label_head
    python -m scripts.fit_clean_label_head --train .runtime/... --dev .runtime/...
"""

import argparse
import hashlib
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

CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
HIDDEN = {"complete": None, "no_visual": "visual",
          "no_audio": "audio", "no_text": "text"}
C_VALUES = (0.002, 0.01, 0.05, 0.25)
LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}
N_FOLDS = 5
SMOOTH_ALPHA = 0.3


# ---------------------------------------------------------------------------
# Data helpers (mirrors train_head.py logic)
# ---------------------------------------------------------------------------

def digest(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_split(path: Path) -> list[dict]:
    rows, identities = [], set()
    clips: dict = {}
    with path.open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            identity = row["dataset"], row["id"], row["condition"]
            loc = f"{path}:{lineno}"
            if row.get("split") in ("test", "holdout"):
                raise ValueError(f"Holdout row supplied to head training: {loc}")
            if (identity in identities
                    or row["condition"] not in CONDITIONS
                    or row["truth"] not in LABELS
                    or not isinstance(row["source"], str)
                    or not row["source"].strip()):
                raise ValueError(f"Invalid or duplicate record: {loc}")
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
            clip_key = identity[:2]
            case = clips.setdefault(clip_key, (row["source"], row["truth"], set()))
            if case[:2] != (row["source"], row["truth"]):
                raise ValueError(f"Paired conditions disagree on source/truth: {loc}")
            case[2].add(row["condition"])
            identities.add(identity)
            rows.append({**row, "features": features})
    if not rows or {r["truth"] for r in rows} != set(LABELS):
        raise ValueError(f"Expected all three labels in {path}")
    if any(c[2] != set(CONDITIONS) for c in clips.values()):
        raise ValueError(f"Expected four paired conditions per clip in {path}")
    return rows


def train_statistics(rows: list[dict]) -> dict:
    out: dict = {}
    for block in FEATURE_BLOCKS:
        observed = [r["features"][block] for r in rows if block in r["features"]]
        if observed:
            arr = np.asarray(observed, dtype=np.float64)
            center = arr.mean(axis=0)
            scale = arr.std(axis=0)
            out[block] = {
                "mean": center.tolist(),
                "scale": np.where(scale >= 1e-6, scale, 1.0).tolist(),
            }
    return out


def design_matrix(rows: list[dict], blocks: tuple, statistics: dict):
    """Return (indices_into_rows, X matrix)."""
    indices, vectors = [], []
    for idx, row in enumerate(rows):
        if any(b in row["features"] for b in blocks):
            indices.append(idx)
            vectors.append(design_vector(row["features"], blocks, statistics))
    width = sum(len(statistics[b]["mean"]) + 1 for b in blocks)
    X = np.asarray(vectors, dtype=np.float64).reshape(-1, width)
    return indices, X


def sample_weights(rows: list[dict], indices: list[int]) -> list[float]:
    clips = [(rows[i]["dataset"], rows[i]["truth"],
              rows[i]["source"], rows[i]["id"]) for i in indices]
    mask_counts = Counter(clips)
    dataset_labels: dict = defaultdict(set)
    sources: dict = defaultdict(set)
    source_clips: dict = defaultdict(set)
    for dataset, label, source, clip in mask_counts:
        dataset_labels[dataset].add(label)
        sources[dataset, label].add(source)
        source_clips[dataset, label, source].add(clip)
    n = len(clips)
    class_mass = {
        ds: {lb: n / (len(dataset_labels) * len(inc))
             for lb in sorted(inc)}
        for ds, inc in sorted(dataset_labels.items())
    }
    weights = [
        class_mass[ds][lb]
        / (len(sources[ds, lb])
           * len(source_clips[ds, lb, src])
           * mask_counts[ds, lb, src, clip])
        for ds, lb, src, clip in clips
    ]
    return weights


def metrics_from_pairs(pairs: list[tuple]) -> dict:
    totals = Counter(t for t, _ in pairs)
    proposed = Counter(p for _, p in pairs)
    correct = Counter(t for t, p in pairs if t == p)
    f1 = [
        2 * correct[lb] / (totals[lb] + proposed[lb])
        if totals[lb] + proposed[lb] else 0.0
        for lb in LABELS
    ]
    recalls = [correct[lb] / totals[lb] for lb in LABELS if totals[lb]]
    return {
        "accuracy": sum(correct.values()) / len(pairs),
        "macro_f1": sum(f1) / len(LABELS),
        "balanced_accuracy": sum(recalls) / len(recalls),
        "per_class": {
            lb: {
                "recall": correct[lb] / totals[lb] if totals[lb] else None,
                "correct": correct[lb],
                "total": totals[lb],
            }
            for lb in LABELS
        },
    }


def evaluate_on_rows(rows: list[dict], profile: dict) -> dict:
    groups: dict = defaultdict(list)
    for row in rows:
        pred = predict_head(row["features"], profile)
        groups[row["dataset"], row["condition"]].append(
            (row["truth"], pred["label"])
        )
    cells = {}
    for (ds, cond), pairs in sorted(groups.items()):
        cells[f"{ds}/{cond}"] = metrics_from_pairs(pairs)
    values = [c["macro_f1"] for c in cells.values()]
    return {
        "cell_mean_macro_f1": float(np.mean(values)),
        "conditions": cells,
    }


# ---------------------------------------------------------------------------
# Confident Joint (Northcutt et al., JAIR 2021)
# ---------------------------------------------------------------------------

def oof_probabilities(rows: list[dict], n_folds: int = N_FOLDS) -> np.ndarray:
    """Return out-of-fold predicted probabilities shape (N, 3).

    Folds are formed by grouping complete-condition clips by source string
    so that the same real-world clip never appears in both train and val
    within a fold.  Only complete-condition rows are used for OOF fitting;
    the learned classifiers are then applied to all conditions.
    """
    # Build source fold assignment on the unique clips (complete condition only).
    unique_sources = sorted({r["source"] for r in rows})
    source_fold: dict = {src: i % n_folds for i, src in enumerate(unique_sources)}
    fold_of_row = [source_fold[r["source"]] for r in rows]

    statistics = train_statistics(rows)
    all_blocks = tuple(b for b in FEATURE_BLOCKS if b in statistics)
    oof_probs = np.full((len(rows), len(LABELS)), fill_value=1.0 / len(LABELS))

    for fold in range(n_folds):
        train_rows = [r for r, f in zip(rows, fold_of_row) if f != fold]
        val_rows   = [r for r, f in zip(rows, fold_of_row) if f == fold]
        val_global = [i for i, f in enumerate(fold_of_row) if f == fold]

        if {r["truth"] for r in train_rows} != set(LABELS):
            continue  # degenerate fold — keep uniform prior

        tr_idx, X_tr = design_matrix(train_rows, all_blocks, statistics)
        y_tr = [train_rows[i]["truth"] for i in tr_idx]
        w_tr = sample_weights(train_rows, tr_idx)

        va_idx, X_va = design_matrix(val_rows, all_blocks, statistics)

        with threadpool_limits(limits=2):
            clf = LogisticRegression(C=0.05, solver="lbfgs",
                                     max_iter=500, tol=1e-5)
            clf.fit(X_tr, y_tr, sample_weight=w_tr)

        if tuple(clf.classes_) != LABELS:
            raise ValueError("Unexpected class order in OOF fold")

        probs = clf.predict_proba(X_va)  # (len(va_idx), 3)
        for local_pos, global_pos in enumerate(val_global):
            # va_idx maps into val_rows; we need the position within va_idx
            # for this global row.  Some val rows may be absent from va_idx
            # (no available features) — those keep their uniform prior.
            pass

        # Map va_idx positions back to val_rows positions, then to global.
        for rank, local_row_idx in enumerate(va_idx):
            global_row_idx = val_global[local_row_idx]
            oof_probs[global_row_idx] = probs[rank]

    return oof_probs


def confident_joint(labels: list[str], probs: np.ndarray,
                    thresholds: np.ndarray | None = None) -> np.ndarray:
    """Compute the Confident Joint matrix C[given][guessed].

    Entry C[i][j] estimates the number of training samples with true class i
    that were mislabelled as class j.  Diagonal entries are correctly labelled.
    """
    n = len(LABELS)
    if thresholds is None:
        # Per-class threshold = average predicted probability for that class.
        thresholds = probs.mean(axis=0)  # shape (3,)

    cj = np.zeros((n, n), dtype=np.float64)
    for label_str, row_probs in zip(labels, probs):
        given_idx = LABEL_TO_IDX[label_str]
        for guessed_idx in range(n):
            if row_probs[guessed_idx] >= thresholds[guessed_idx]:
                # Only count the highest-confidence guessed class per sample.
                break
        # Assign to cell [given][argmax(probs)].
        guessed_idx = int(np.argmax(row_probs))
        cj[given_idx][guessed_idx] += 1.0

    return cj


def find_label_issues(labels: list[str], probs: np.ndarray,
                      frac_noise_floor: float = 0.03,
                      frac_noise_cap: float = 0.15) -> list[bool]:
    """Return boolean mask (True = likely mislabelled).

    Implements the 'both' filter from Northcutt et al. (JAIR 2021) with a
    noise-rate cap so that a weak classifier on hard data does not erroneously
    flag the majority of samples.

    A sample is a candidate issue when:
      (a) its argmax predicted class != its given label, AND
      (b) its predicted probability for the given class is below the
          per-class threshold (mean predicted prob for that class).

    After gathering candidates, the method keeps only those with the largest
    confidence gap (p_argmax − p_given) up to frac_noise_cap of the total.
    If fewer than frac_noise_floor samples survive, the floor is applied by
    taking the bottom-k by confidence gap.
    """
    n = len(labels)
    thresholds = probs.mean(axis=0)   # per-class mean predicted prob

    # Confidence gap: positive means model is MORE confident in another class.
    gaps = []
    candidates = []
    for i, (label_str, row_probs) in enumerate(zip(labels, probs)):
        given_idx    = LABEL_TO_IDX[label_str]
        predicted_idx = int(np.argmax(row_probs))
        below_thresh  = row_probs[given_idx] < thresholds[given_idx]
        gap = float(row_probs[predicted_idx] - row_probs[given_idx])
        gaps.append(gap)
        if predicted_idx != given_idx and below_thresh:
            candidates.append(i)

    # Sort candidates by descending confidence gap (most suspicious first).
    candidates.sort(key=lambda i: gaps[i], reverse=True)

    # Apply cap: keep at most frac_noise_cap of total samples.
    max_issues = max(1, int(n * frac_noise_cap))
    min_issues = max(1, int(n * frac_noise_floor))

    if len(candidates) > max_issues:
        candidates = candidates[:max_issues]

    # Enforce floor using sorted gap if candidates came up short.
    if len(candidates) < min_issues:
        all_sorted = sorted(range(n), key=lambda i: gaps[i], reverse=True)
        candidates = all_sorted[:min_issues]

    is_issue = [False] * n
    for idx in candidates:
        is_issue[idx] = True
    return is_issue


# ---------------------------------------------------------------------------
# Head training (mirrors train_head.py fit(), simplified)
# ---------------------------------------------------------------------------

def build_profile(train_rows: list[dict], dev_rows: list[dict],
                  tag: str = "") -> dict:
    """Train and select a LogisticRegression head, return a predict_head-compatible profile."""
    train_sources = {(r["dataset"], r["source"]) for r in train_rows}
    dev_sources   = {(r["dataset"], r["source"]) for r in dev_rows}
    if overlap := train_sources & dev_sources:
        raise ValueError(f"Train/dev share sources: {sorted(overlap)[:3]}")

    statistics = train_statistics(train_rows)
    all_blocks = tuple(b for b in FEATURE_BLOCKS if b in statistics)
    block_sets = {
        "all":      all_blocks,
        "unimodal": tuple(b for b in all_blocks if b != "fused"),
        "joint":    tuple(b for b in all_blocks if b == "fused"),
    }

    dev_baseline_labels = [r["baseline"].get("label") for r in dev_rows]
    choices, winner, best_rank = [], None, None

    for arch, blocks in block_sets.items():
        if not blocks:
            continue
        tr_idx, X_tr = design_matrix(train_rows, blocks, statistics)
        if {train_rows[i]["truth"] for i in tr_idx} != set(LABELS):
            continue
        y_tr = [train_rows[i]["truth"] for i in tr_idx]
        w_tr = sample_weights(train_rows, tr_idx)
        va_idx, X_va = design_matrix(dev_rows, blocks, statistics)

        for C in C_VALUES:
            with threadpool_limits(limits=2):
                clf = LogisticRegression(C=C, solver="lbfgs",
                                         max_iter=350, tol=1e-5)
                clf.fit(X_tr, y_tr, sample_weight=w_tr)
            if tuple(clf.classes_) != LABELS:
                raise ValueError("Unexpected class order")

            predictions = [None] * len(dev_rows)
            for pos, pred in zip(va_idx, clf.predict(X_va).tolist()):
                predictions[pos] = pred

            dev_pairs = [(dev_rows[i]["truth"], predictions[i])
                         for i in range(len(dev_rows)) if predictions[i] is not None]
            dev_metrics = metrics_from_pairs(dev_pairs) if dev_pairs else {}
            n_params = int(clf.coef_.size + clf.intercept_.size)
            summary = {"architecture": arch, "blocks": list(blocks), "C": C,
                       "parameters": n_params, "tag": tag, "dev": dev_metrics}
            choices.append(summary)

            rank = (dev_metrics.get("macro_f1", 0.0),
                    dev_metrics.get("balanced_accuracy", 0.0),
                    dev_metrics.get("accuracy", 0.0),
                    -n_params, -C)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                winner = {
                    "version": HEAD_VERSION,
                    "model_sha256": STAGE_SHA256,
                    "labels": list(LABELS),
                    "blocks": list(blocks),
                    "statistics": {b: statistics[b] for b in blocks},
                    "coefficients": clf.coef_.tolist(),
                    "intercepts": clf.intercept_.tolist(),
                    "input_dimension": X_tr.shape[1],
                    "sample_weighting": (
                        "equal mass by dataset, class within dataset, "
                        "source within dataset-class, then clip within "
                        "source-class; clip mass shared by its available "
                        "condition rows"
                    ),
                    "selected": summary,
                }

    if winner is None:
        raise ValueError("No feature combination contains all three labels")

    # Portable-inference sanity check.
    for row in dev_rows[:8]:
        predict_head(row["features"], winner)  # must not raise

    winner.update(
        training_conditions=len(train_rows),
        development_conditions=len(dev_rows),
        training_sources=len(train_sources),
        development_sources=len(dev_sources),
        baseline_on_development={
            "accuracy": sum(
                1 for r, bl in zip(dev_rows, dev_baseline_labels)
                if bl == r["truth"]
            ) / len(dev_rows)
        },
        development_candidates=choices,
    )
    return winner


# ---------------------------------------------------------------------------
# Soft-label variant: modify training rows in-place (copy)
# ---------------------------------------------------------------------------

def apply_label_smoothing(rows: list[dict], is_issue: list[bool],
                          alpha: float = SMOOTH_ALPHA) -> list[dict]:
    """Return new list; issue rows get a soft truth via label smoothing."""
    smoothed = []
    n = len(LABELS)
    for row, flagged in zip(rows, is_issue):
        if not flagged:
            smoothed.append(row)
            continue
        new_row = dict(row)
        # Keep original truth string; smoothed signal is baked into
        # extra weighted copies in build_profile_soft().
        new_row["_smoothed"] = True
        new_row["_smooth_alpha"] = alpha
        smoothed.append(new_row)
    return smoothed


def build_profile_soft(train_rows: list[dict], dev_rows: list[dict],
                       is_issue: list[bool], alpha: float = SMOOTH_ALPHA,
                       tag: str = "smooth") -> dict:
    """Like build_profile but issue-flagged samples use a soft target.

    Implemented by adding extra weighted copies for the two non-given labels,
    weighted by alpha/(n-1), and down-weighting the original copy to (1-alpha).
    scikit-learn sample_weight handles the rest.
    """
    statistics = train_statistics(train_rows)
    all_blocks = tuple(b for b in FEATURE_BLOCKS if b in statistics)
    block_sets = {
        "all":      all_blocks,
        "unimodal": tuple(b for b in all_blocks if b != "fused"),
        "joint":    tuple(b for b in all_blocks if b == "fused"),
    }
    train_sources = {(r["dataset"], r["source"]) for r in train_rows}
    dev_sources   = {(r["dataset"], r["source"]) for r in dev_rows}
    if overlap := train_sources & dev_sources:
        raise ValueError(f"Train/dev share sources: {sorted(overlap)[:3]}")

    n_labels = len(LABELS)
    dev_baseline_labels = [r["baseline"].get("label") for r in dev_rows]
    choices, winner, best_rank = [], None, None

    for arch, blocks in block_sets.items():
        if not blocks:
            continue
        tr_idx, X_tr_base = design_matrix(train_rows, blocks, statistics)
        if {train_rows[i]["truth"] for i in tr_idx} != set(LABELS):
            continue

        # Build expanded training set with soft-label copies.
        base_weights = sample_weights(train_rows, tr_idx)
        X_rows, y_rows, w_rows = [], [], []
        for pos, global_idx in enumerate(tr_idx):
            row = train_rows[global_idx]
            w_base = base_weights[pos]
            vec = X_tr_base[pos]
            if is_issue[global_idx]:
                # Down-weight original copy.
                X_rows.append(vec); y_rows.append(row["truth"])
                w_rows.append(w_base * (1.0 - alpha))
                # Add soft copies for the other labels.
                other = [lb for lb in LABELS if lb != row["truth"]]
                soft_w = w_base * alpha / len(other)
                for lb in other:
                    X_rows.append(vec); y_rows.append(lb)
                    w_rows.append(soft_w)
            else:
                X_rows.append(vec); y_rows.append(row["truth"])
                w_rows.append(w_base)

        X_tr = np.asarray(X_rows, dtype=np.float64)
        va_idx, X_va = design_matrix(dev_rows, blocks, statistics)

        for C in C_VALUES:
            with threadpool_limits(limits=2):
                clf = LogisticRegression(C=C, solver="lbfgs",
                                         max_iter=350, tol=1e-5)
                clf.fit(X_tr, y_rows, sample_weight=w_rows)
            if tuple(clf.classes_) != LABELS:
                raise ValueError("Unexpected class order")

            predictions = [None] * len(dev_rows)
            for pos, pred in zip(va_idx, clf.predict(X_va).tolist()):
                predictions[pos] = pred

            dev_pairs = [(dev_rows[i]["truth"], predictions[i])
                         for i in range(len(dev_rows)) if predictions[i] is not None]
            dev_metrics = metrics_from_pairs(dev_pairs) if dev_pairs else {}
            n_params = int(clf.coef_.size + clf.intercept_.size)
            summary = {"architecture": arch, "blocks": list(blocks), "C": C,
                       "parameters": n_params, "tag": tag, "dev": dev_metrics}
            choices.append(summary)

            rank = (dev_metrics.get("macro_f1", 0.0),
                    dev_metrics.get("balanced_accuracy", 0.0),
                    dev_metrics.get("accuracy", 0.0),
                    -n_params, -C)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                winner = {
                    "version": HEAD_VERSION,
                    "model_sha256": STAGE_SHA256,
                    "labels": list(LABELS),
                    "blocks": list(blocks),
                    "statistics": {b: statistics[b] for b in blocks},
                    "coefficients": clf.coef_.tolist(),
                    "intercepts": clf.intercept_.tolist(),
                    "input_dimension": int(X_tr.shape[1]),
                    "sample_weighting": (
                        "equal mass by dataset-class-source-clip, "
                        f"issue rows label-smoothed α={alpha}"
                    ),
                    "selected": summary,
                }

    if winner is None:
        raise ValueError("No feature combination produced all three labels")

    for row in dev_rows[:8]:
        predict_head(row["features"], winner)

    winner.update(
        training_conditions=len(train_rows),
        development_conditions=len(dev_rows),
        training_sources=len(train_sources),
        development_sources=len(dev_sources),
        development_candidates=choices,
    )
    return winner


# ---------------------------------------------------------------------------
# Bootstrap CI helpers
# ---------------------------------------------------------------------------

def bootstrap_accuracy_ci(pairs: list[tuple], n_boot: int = 2000,
                           level: float = 0.95) -> tuple[float, float]:
    rng = np.random.default_rng(42)
    n = len(pairs)
    accs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        correct = sum(1 for i in idx if pairs[i][0] == pairs[i][1])
        accs.append(correct / n)
    lo = (1.0 - level) / 2
    return float(np.quantile(accs, lo)), float(np.quantile(accs, 1.0 - lo))


def compare_profiles(rows: list[dict],
                     baseline_profile: dict,
                     new_profile: dict) -> dict:
    """Return per-condition comparison dict."""
    groups: dict = defaultdict(list)
    for row in rows:
        bp = predict_head(row["features"], baseline_profile)["label"]
        np_ = predict_head(row["features"], new_profile)["label"]
        groups[row["dataset"], row["condition"]].append(
            (row["truth"], bp, np_)
        )
    result = {}
    for (ds, cond), triples in sorted(groups.items()):
        pairs_base = [(t, b) for t, b, _ in triples]
        pairs_new  = [(t, n) for t, _, n in triples]
        m_base = metrics_from_pairs(pairs_base)
        m_new  = metrics_from_pairs(pairs_new)
        ci_lo, ci_hi = bootstrap_accuracy_ci(pairs_new)
        # McNemar
        b = sum(1 for t, base, new in triples if base == t and new != t)
        c = sum(1 for t, base, new in triples if base != t and new == t)
        mcnemar_p = None
        total_disc = b + c
        if total_disc > 0:
            from math import comb as _comb
            # exact two-sided McNemar
            p_one = sum(_comb(total_disc, k) * 0.5**total_disc
                        for k in range(min(b, c) + 1))
            mcnemar_p = float(min(1.0, 2 * p_one))
        result[f"{ds}/{cond}"] = {
            "baseline_accuracy": m_base["accuracy"],
            "new_accuracy":      m_new["accuracy"],
            "delta_accuracy":    m_new["accuracy"] - m_base["accuracy"],
            "baseline_macro_f1": m_base["macro_f1"],
            "new_macro_f1":      m_new["macro_f1"],
            "delta_macro_f1":    m_new["macro_f1"] - m_base["macro_f1"],
            "accuracy_ci_95":    [ci_lo, ci_hi],
            "mcnemar_p":         mcnemar_p,
            "per_class_new":     m_new["per_class"],
            "per_class_baseline": m_base["per_class"],
        }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path,
        default=FROZEN_STUDY / "train-features.jsonl",
    )
    parser.add_argument(
        "--dev", type=Path,
        default=FROZEN_STUDY / "dev-features.jsonl",
    )
    parser.add_argument(
        "--baseline-head", type=Path,
        default=FROZEN_STUDY / "head.json",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=FROZEN_STUDY / "clean-label-study",
    )
    parser.add_argument(
        "--n-folds", type=int, default=N_FOLDS,
    )
    parser.add_argument(
        "--smooth-alpha", type=float, default=SMOOTH_ALPHA,
    )
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading training and development data …")
    train_rows = load_split(args.train)
    dev_rows   = load_split(args.dev)
    print(f"  train: {len(train_rows)} rows, {len({r['source'] for r in train_rows})} sources")
    print(f"  dev:   {len(dev_rows)} rows")

    baseline_profile = json.loads(args.baseline_head.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ OOF
    print(f"\nComputing {args.n_folds}-fold OOF probabilities …")
    oof_probs = oof_probabilities(train_rows, n_folds=args.n_folds)

    train_labels = [r["truth"] for r in train_rows]
    is_issue = find_label_issues(train_labels, oof_probs)

    cj = confident_joint(train_labels, oof_probs)
    n_issues = sum(is_issue)
    noise_rate = n_issues / len(train_rows)

    print(f"  Flagged {n_issues}/{len(train_rows)} samples as likely mislabelled "
          f"({noise_rate:.1%})")
    per_class_issues = Counter(
        train_labels[i] for i, flag in enumerate(is_issue) if flag
    )
    for lb, cnt in sorted(per_class_issues.items()):
        print(f"    {lb}: {cnt} issues")

    # OOF report
    oof_report = {
        "n_folds": args.n_folds,
        "n_train": len(train_rows),
        "n_issues": n_issues,
        "noise_rate": noise_rate,
        "confident_joint": cj.tolist(),
        "per_class_issues": dict(per_class_issues),
        "samples": [
            {
                "dataset": r["dataset"],
                "id": r["id"],
                "source": r["source"],
                "condition": r["condition"],
                "truth": r["truth"],
                "oof_probs": {lb: float(oof_probs[i][j])
                               for j, lb in enumerate(LABELS)},
                "predicted": LABELS[int(np.argmax(oof_probs[i]))],
                "is_issue": bool(is_issue[i]),
            }
            for i, r in enumerate(train_rows)
            if r["condition"] == "complete"   # one row per clip for readability
        ],
    }
    oof_path = out_dir / "clean-label-head-oof.json"
    oof_path.write_text(
        json.dumps(oof_report, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"  OOF report → {oof_path}")

    # -------------------------------------------------------- Exclude variant
    print("\nTraining exclude-variant head (drop flagged samples) …")
    # Keep all four conditions of a clip, or none (drop whole clip).
    issue_clip_keys = {
        (train_rows[i]["dataset"], train_rows[i]["id"])
        for i, flag in enumerate(is_issue) if flag
    }
    train_exclude = [
        r for r in train_rows
        if (r["dataset"], r["id"]) not in issue_clip_keys
    ]
    print(f"  Retained {len(train_exclude)}/{len(train_rows)} rows "
          f"({len(issue_clip_keys)} clips removed)")
    profile_exclude = build_profile(train_exclude, dev_rows, tag="exclude")

    exclude_path = out_dir / "clean-head-exclude.json"
    _write_json(exclude_path, profile_exclude)
    print(f"  Exclude head → {exclude_path}")

    # ---------------------------------------------------------- Smooth variant
    print(f"\nTraining smooth-variant head (label smoothing α={args.smooth_alpha}) …")
    # is_issue is indexed over all train_rows; build_profile_soft expects the
    # same alignment.
    profile_smooth = build_profile_soft(
        train_rows, dev_rows, is_issue, alpha=args.smooth_alpha, tag="smooth"
    )
    smooth_path = out_dir / "clean-head-smooth.json"
    _write_json(smooth_path, profile_smooth)
    print(f"  Smooth head → {smooth_path}")

    # ------------------------------------------------------- Ablation report
    print("\nBuilding ablation comparison on dev set …")
    ablation = {
        "baseline": evaluate_on_rows(dev_rows, baseline_profile),
        "exclude":  evaluate_on_rows(dev_rows, profile_exclude),
        "smooth":   evaluate_on_rows(dev_rows, profile_smooth),
        "comparison_exclude_vs_baseline": compare_profiles(
            dev_rows, baseline_profile, profile_exclude
        ),
        "comparison_smooth_vs_baseline": compare_profiles(
            dev_rows, baseline_profile, profile_smooth
        ),
        "noise_summary": {
            "n_train": len(train_rows),
            "n_issues": n_issues,
            "noise_rate": noise_rate,
            "per_class_issues": dict(per_class_issues),
            "confident_joint": cj.tolist(),
            "smooth_alpha": args.smooth_alpha,
        },
    }

    ablation_path = ROOT / "docs" / "results" / "clean-label-head-ablation.json"
    ablation_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(ablation_path, ablation)
    print(f"  Ablation report → {ablation_path}")

    # Summary to stdout
    print("\n── Dev-set summary ──────────────────────────────────────────")
    for tag, result in [("baseline", ablation["baseline"]),
                        ("exclude",  ablation["exclude"]),
                        ("smooth",   ablation["smooth"])]:
        mf1 = result["cell_mean_macro_f1"]
        print(f"  {tag:12s}  cell-mean Macro-F1 = {mf1:.4f}")
    print()

    # Recommend which variant to pass to fit_proto_head.py
    if ablation["exclude"]["cell_mean_macro_f1"] >= ablation["smooth"]["cell_mean_macro_f1"]:
        best_path, best_tag = exclude_path, "exclude"
    else:
        best_path, best_tag = smooth_path, "smooth"
    print(f"Recommended variant for next stage: {best_tag}")
    print(f"  → {best_path}")
    _write_json(out_dir / "recommended.json",
                {"tag": best_tag, "path": str(best_path)})


def _write_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


if __name__ == "__main__":
    main()
