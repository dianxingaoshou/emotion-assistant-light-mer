"""Uncertainty-aware fusion of the prototype head and the legacy teacher.

Replaces the fixed equal-weight fusion with entropy-based confidence weighting:

    u_m = H(p_m) / log(3)          # normalised entropy ∈ [0, 1]
    w_m ∝ (1 − u_m)^α              # higher confidence → more weight
    p_fused = w1·p1 + w2·p2        # convex combination

After fusion the existing fixed neutral-protection rule is applied unchanged.

References
----------
- Sensoy et al., "Evidential Deep Learning to Quantify Classification
  Uncertainty", NeurIPS 2018
- Han et al., "Trusted Multi-View Classification", ICLR 2021
- Zhao et al., "Missing Modality Imagination Network for Emotion Recognition
  with Uncertain Missing Modalities", ACL 2021

Output files
------------
  <output-dir>/uncertainty-fusion-policy.json  – policy for the runtime
  docs/results/uncertainty-fusion-ablation.json – comparison report

Usage (from project root):
    python -m scripts.fit_uncertainty_fusion
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RELEASE = ROOT / ".runtime" / "publish" / "qwen-review-guard-release"
FROZEN_STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
sys.path.insert(0, str(RELEASE))

from emotion_assistant.light_mer_head import LABELS, predict_head
from scripts.desktop_light_mer_runtime import STAGE_SHA256

LABEL_TO_IDX = {lb: i for i, lb in enumerate(LABELS)}
ALPHA_VALUES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
NEUTRAL_PROTECT_STRENGTHS = (0.3, 0.4, 0.5)   # mirrors existing fixed guard


# ---------------------------------------------------------------------------
# Shared metric helpers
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


def bootstrap_ci(pairs: list[tuple], n_boot: int = 2000) -> tuple:
    rng = np.random.default_rng(42)
    n = len(pairs)
    accs = [
        sum(1 for i in rng.integers(0, n, n) if pairs[i][0] == pairs[i][1]) / n
        for _ in range(n_boot)
    ]
    return float(np.quantile(accs, 0.025)), float(np.quantile(accs, 0.975))


# ---------------------------------------------------------------------------
# Entropy-weighted fusion
# ---------------------------------------------------------------------------

def entropy(probs: np.ndarray) -> float:
    """Shannon entropy of a probability vector (nats → bits via /log3)."""
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.dot(p, np.log(p)) / math.log(len(LABELS)))


def fuse_scores(scores1: dict, scores2: dict, alpha: float) -> dict:
    """Convex combination weighted by confidence (1 − normalised entropy)^α."""
    p1 = np.asarray([scores1[lb] for lb in LABELS], dtype=np.float64)
    p2 = np.asarray([scores2[lb] for lb in LABELS], dtype=np.float64)
    u1, u2 = entropy(p1), entropy(p2)
    w1 = (1.0 - u1) ** alpha
    w2 = (1.0 - u2) ** alpha
    total = w1 + w2
    if total < 1e-12:
        combined = (p1 + p2) / 2.0
    else:
        combined = (w1 * p1 + w2 * p2) / total
    return {lb: float(combined[i]) for i, lb in enumerate(LABELS)}


def apply_neutral_protection(fused: dict, light_scores: dict,
                              teacher_scores: dict,
                              strength: float) -> dict:
    """Replicate the fixed neutral-protection rule.

    When the Light-MER head or teacher supports neutral, boost the neutral
    score by `strength` and re-normalise.  This mirrors the project's existing
    fixed neutral-protection logic.
    """
    light_label  = max(light_scores,   key=light_scores.__getitem__)
    teacher_label = max(teacher_scores, key=teacher_scores.__getitem__)
    if "neutral" in (light_label, teacher_label):
        scores = dict(fused)
        scores["neutral"] = min(1.0, scores["neutral"] + strength
                                * (1.0 - scores["neutral"]))
        total = sum(scores.values())
        return {lb: v / total for lb, v in scores.items()}
    return fused


# ---------------------------------------------------------------------------
# Data loading helpers (reuse from sibling scripts)
# ---------------------------------------------------------------------------

def _import_load_split():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fit_clean_label_head",
        HERE / "fit_clean_label_head.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_split


def _import_predict_proto():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fit_proto_head",
        HERE / "fit_proto_head.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.predict_proto_head


# ---------------------------------------------------------------------------
# Legacy teacher scores loader
# ---------------------------------------------------------------------------

def load_teacher_scores(rows: list[dict]) -> dict:
    """Extract the teacher's pre-computed scores from the baseline field.

    Returns {(dataset, id, condition): {"negative":…, "neutral":…, "positive":…}}
    """
    out = {}
    for row in rows:
        bl = row["baseline"]
        scores = bl.get("scores")
        if not scores:
            continue
        key = (row["dataset"], row["id"], row["condition"])
        norm_scores = {lb: float(scores.get(lb, 0.0)) for lb in LABELS}
        total = sum(norm_scores.values())
        if total > 1e-12:
            norm_scores = {lb: v / total for lb, v in norm_scores.items()}
        out[key] = norm_scores
    return out


# ---------------------------------------------------------------------------
# Grid-search fitting
# ---------------------------------------------------------------------------

def fit(train_rows: list[dict], dev_rows: list[dict],
        head_profile: dict, predict_head_fn) -> dict:
    """Grid-search alpha and neutral_protect_strength on dev_rows.

    Returns policy dict with the best hyperparameters.
    """
    teacher_scores_dev = load_teacher_scores(dev_rows)
    candidates = []
    best_rank, best_policy = None, None

    for alpha in ALPHA_VALUES:
        for np_strength in NEUTRAL_PROTECT_STRENGTHS:
            pairs_by_cell: dict = defaultdict(list)

            for row in dev_rows:
                key = (row["dataset"], row["id"], row["condition"])
                teacher_sc = teacher_scores_dev.get(key)
                head_result = predict_head_fn(row["features"], head_profile)
                head_sc = head_result.get("scores")

                if head_sc is None and teacher_sc is None:
                    continue

                # Fall back to available scores when one is missing.
                if head_sc is None:
                    fused = teacher_sc
                elif teacher_sc is None:
                    fused = head_sc
                else:
                    fused = fuse_scores(head_sc, teacher_sc, alpha)
                    fused = apply_neutral_protection(
                        fused, head_sc, teacher_sc, np_strength
                    )

                pred = max(fused, key=fused.__getitem__)
                pairs_by_cell[row["dataset"], row["condition"]].append(
                    (row["truth"], pred)
                )

            if not pairs_by_cell:
                continue

            cell_mf1s = []
            for pairs in pairs_by_cell.values():
                m = metrics_from_pairs(pairs)
                cell_mf1s.append(m["macro_f1"])
            mean_mf1 = float(np.mean(cell_mf1s))

            all_pairs = [p for ps in pairs_by_cell.values() for p in ps]
            overall_m = metrics_from_pairs(all_pairs)

            summary = {
                "alpha": alpha,
                "neutral_protect_strength": np_strength,
                "cell_mean_macro_f1": mean_mf1,
                "dev": overall_m,
            }
            candidates.append(summary)

            rank = (mean_mf1,
                    overall_m["balanced_accuracy"],
                    overall_m["accuracy"],
                    -alpha)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_policy = {
                    "version":                   "uncertainty-fusion-v1",
                    "model_sha256":              STAGE_SHA256,
                    "alpha":                     alpha,
                    "neutral_protect_strength":  np_strength,
                    "labels":                    list(LABELS),
                    "selected":                  summary,
                    "candidates":                candidates,
                    "description": (
                        "Entropy-weighted fusion: w_m ∝ (1 − H(p_m)/log3)^alpha. "
                        "Neutral protection: when head or teacher predicts neutral, "
                        "boost neutral score by strength × (1 − score_neutral)."
                    ),
                }

    if best_policy is None:
        raise ValueError("No valid configuration found — check head and teacher data")
    return best_policy


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_fusion(rows: list[dict], policy: dict,
                    head_profile: dict, predict_head_fn) -> dict:
    teacher_scores = load_teacher_scores(rows)
    alpha      = policy["alpha"]
    np_strength = policy["neutral_protect_strength"]

    groups: dict = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["id"], row["condition"])
        teacher_sc = teacher_scores.get(key)
        head_result = predict_head_fn(row["features"], head_profile)
        head_sc = head_result.get("scores")

        if head_sc is None and teacher_sc is None:
            continue
        if head_sc is None:
            fused = teacher_sc
        elif teacher_sc is None:
            fused = head_sc
        else:
            fused = fuse_scores(head_sc, teacher_sc, alpha)
            fused = apply_neutral_protection(fused, head_sc, teacher_sc, np_strength)

        pred = max(fused, key=fused.__getitem__)
        groups[row["dataset"], row["condition"]].append((row["truth"], pred))

    cells = {}
    for (ds, cond), pairs in sorted(groups.items()):
        cells[f"{ds}/{cond}"] = metrics_from_pairs(pairs)
    mf1s = [c["macro_f1"] for c in cells.values()]
    return {"cell_mean_macro_f1": float(np.mean(mf1s)), "conditions": cells}


def evaluate_equal_weight(rows: list[dict], head_profile: dict,
                           predict_head_fn,
                           neutral_protect_strength: float = 0.5) -> dict:
    """Baseline: equal-weight fusion with same neutral-protection strength."""
    teacher_scores = load_teacher_scores(rows)
    groups: dict = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["id"], row["condition"])
        teacher_sc = teacher_scores.get(key)
        head_result = predict_head_fn(row["features"], head_profile)
        head_sc = head_result.get("scores")

        if head_sc is None and teacher_sc is None:
            continue
        if head_sc is None:
            fused = teacher_sc
        elif teacher_sc is None:
            fused = head_sc
        else:
            p1 = np.asarray([head_sc[lb]    for lb in LABELS])
            p2 = np.asarray([teacher_sc[lb] for lb in LABELS])
            avg = (p1 + p2) / 2.0
            fused_d = {lb: float(avg[i]) for i, lb in enumerate(LABELS)}
            fused = apply_neutral_protection(
                fused_d, head_sc, teacher_sc, neutral_protect_strength
            )

        pred = max(fused, key=fused.__getitem__)
        groups[row["dataset"], row["condition"]].append((row["truth"], pred))

    cells = {}
    for (ds, cond), pairs in sorted(groups.items()):
        cells[f"{ds}/{cond}"] = metrics_from_pairs(pairs)
    mf1s = [c["macro_f1"] for c in cells.values()]
    return {"cell_mean_macro_f1": float(np.mean(mf1s)), "conditions": cells}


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
        "--head", type=Path, default=None,
        help="Path to proto-head.json (or clean-head-*.json / head.json). "
             "Defaults to proto-head-study/proto-head.json if it exists, "
             "otherwise falls back to the original head.json.",
    )
    parser.add_argument("--output-dir", type=Path,
                        default=FROZEN_STUDY / "uncertainty-fusion-study")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    load_split = _import_load_split()
    predict_proto_head = _import_predict_proto()

    # Choose head profile.
    if args.head is not None:
        head_path = args.head
    else:
        default_proto = FROZEN_STUDY / "proto-head-study" / "proto-head.json"
        head_path = default_proto if default_proto.exists() \
            else FROZEN_STUDY / "head.json"

    print(f"Loading head: {head_path}")
    head_raw = json.loads(head_path.read_text(encoding="utf-8"))

    # Dispatch between proto-head and legacy head.
    if head_raw.get("version") == "light-mer-proto-head-v1":
        predict_fn = predict_proto_head
        print("  Using prototype head inference.")
    else:
        predict_fn = predict_head
        print("  Using legacy logistic-regression head inference.")

    print("Loading data …")
    train_rows = load_split(args.train)
    dev_rows   = load_split(args.dev)
    print(f"  train: {len(train_rows)}, dev: {len(dev_rows)}")

    print("\nGrid-searching alpha and neutral_protect_strength on dev …")
    policy = fit(train_rows, dev_rows, head_raw, predict_fn)
    sel = policy["selected"]
    print(f"  Best: alpha={sel['alpha']}, "
          f"neutral_protect_strength={sel['neutral_protect_strength']}")
    print(f"  Dev cell-mean Macro-F1: {sel['cell_mean_macro_f1']:.4f}")

    policy_path = out_dir / "uncertainty-fusion-policy.json"
    _write_json(policy_path, policy)
    print(f"  Policy → {policy_path}")

    # Compare against equal-weight fusion on dev.
    print("\nEvaluating on dev …")
    res_equal = evaluate_equal_weight(
        dev_rows, head_raw, predict_fn,
        neutral_protect_strength=sel["neutral_protect_strength"],
    )
    res_unc = evaluate_fusion(dev_rows, policy, head_raw, predict_fn)

    # Build comparison with per-condition delta and CI.
    comparison = {}
    for cond_key in res_equal["conditions"]:
        m_eq  = res_equal["conditions"][cond_key]
        m_unc = res_unc["conditions"].get(cond_key, {})
        comparison[cond_key] = {
            "equal_weight_macro_f1":  m_eq.get("macro_f1"),
            "uncertainty_macro_f1":   m_unc.get("macro_f1"),
            "delta_macro_f1": (
                (m_unc.get("macro_f1") or 0.0)
                - (m_eq.get("macro_f1") or 0.0)
            ),
            "equal_weight_accuracy":  m_eq.get("accuracy"),
            "uncertainty_accuracy":   m_unc.get("accuracy"),
            "delta_accuracy": (
                (m_unc.get("accuracy") or 0.0)
                - (m_eq.get("accuracy") or 0.0)
            ),
            "per_class_uncertainty": m_unc.get("per_class", {}),
        }

    ablation = {
        "equal_weight":  res_equal,
        "uncertainty":   res_unc,
        "comparison":    comparison,
        "best_policy":   {k: v for k, v in policy.items()
                          if k != "candidates"},
    }
    ablation_path = ROOT / "docs" / "results" / "uncertainty-fusion-ablation.json"
    ablation_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(ablation_path, ablation)
    print(f"  Ablation report → {ablation_path}")

    print("\n── Dev-set summary ──────────────────────────────────────────")
    for tag, res in [("equal-weight", res_equal), ("uncertainty", res_unc)]:
        print(f"  {tag:16s}  cell-mean Macro-F1 = "
              f"{res['cell_mean_macro_f1']:.4f}")

    _write_json(out_dir / "recommended.json",
                {"policy_path": str(policy_path),
                 "head_path":   str(head_path)})
    print(f"\nPolicy saved → {policy_path}")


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
