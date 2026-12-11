"""Unified ablation evaluator for the modular improvement pipeline.

Runs experiments E0–E3 (and optionally E4) on the development set and
produces a single comparison table with per-condition metrics, deltas,
bootstrap CIs, and McNemar p-values.

Experiment IDs
--------------
  E0  Baseline: original head.json + legacy teacher + fixed neutral protection
  E1a Clean-label (exclude variant) + legacy teacher + fixed neutral protection
  E1b Clean-label (smooth variant)  + legacy teacher + fixed neutral protection
  E2  Best E1 + proto head          + legacy teacher + fixed neutral protection
  E3  E2 + uncertainty-aware fusion (entropy-weighted, trained strength)

Usage (from project root):
    python -m scripts.evaluate_modular_ablation
    python -m scripts.evaluate_modular_ablation --also-test   # run on test-features.jsonl too
"""

import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from math import comb as _comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RELEASE = ROOT / ".runtime" / "publish" / "qwen-review-guard-release"
FROZEN_STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
sys.path.insert(0, str(RELEASE))

from emotion_assistant.light_mer_head import LABELS, predict_head


# ---------------------------------------------------------------------------
# Dynamic imports from sibling scripts
# ---------------------------------------------------------------------------

def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_cl_mod   = None
_pt_mod   = None
_uf_mod   = None


def _cl():
    global _cl_mod
    if _cl_mod is None:
        _cl_mod = _load_module("fit_clean_label_head", HERE / "fit_clean_label_head.py")
    return _cl_mod


def _pt():
    global _pt_mod
    if _pt_mod is None:
        _pt_mod = _load_module("fit_proto_head", HERE / "fit_proto_head.py")
    return _pt_mod


def _uf():
    global _uf_mod
    if _uf_mod is None:
        _uf_mod = _load_module("fit_uncertainty_fusion", HERE / "fit_uncertainty_fusion.py")
    return _uf_mod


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


def bootstrap_ci(pairs: list[tuple], n_boot: int = 2000) -> tuple:
    rng = np.random.default_rng(42)
    n = len(pairs)
    accs = [
        sum(1 for i in rng.integers(0, n, n) if pairs[i][0] == pairs[i][1]) / n
        for _ in range(n_boot)
    ]
    return float(np.quantile(accs, 0.025)), float(np.quantile(accs, 0.975))


def mcnemar_p(ref_pairs: list[tuple], new_pairs: list[tuple]) -> float | None:
    """Exact two-sided McNemar p-value comparing ref vs new on same samples."""
    if len(ref_pairs) != len(new_pairs):
        return None
    b = sum(1 for (t, r), (_, n) in zip(ref_pairs, new_pairs)
            if r == t and n != t)
    c = sum(1 for (t, r), (_, n) in zip(ref_pairs, new_pairs)
            if r != t and n == t)
    total = b + c
    if total == 0:
        return 1.0
    p_one = sum(_comb(total, k) * 0.5 ** total for k in range(min(b, c) + 1))
    return float(min(1.0, 2 * p_one))


# ---------------------------------------------------------------------------
# Prediction collectors
# ---------------------------------------------------------------------------

def collect_predictions_head(rows: list[dict], profile: dict,
                               predict_fn) -> dict:
    """Return {(dataset, id, condition): predicted_label}."""
    out = {}
    for row in rows:
        res = predict_fn(row["features"], profile)
        key = (row["dataset"], row["id"], row["condition"])
        out[key] = res.get("label")
    return out


def collect_predictions_fusion(rows: list[dict], policy: dict,
                                 head_profile: dict, predict_fn) -> dict:
    uf = _uf()
    teacher_scores = uf.load_teacher_scores(rows)
    alpha      = policy["alpha"]
    np_strength = policy["neutral_protect_strength"]
    out = {}
    for row in rows:
        key = (row["dataset"], row["id"], row["condition"])
        teacher_sc = teacher_scores.get(key)
        head_res   = predict_fn(row["features"], head_profile)
        head_sc    = head_res.get("scores")
        if head_sc is None and teacher_sc is None:
            out[key] = None
            continue
        if head_sc is None:
            fused = teacher_sc
        elif teacher_sc is None:
            fused = head_sc
        else:
            fused = uf.fuse_scores(head_sc, teacher_sc, alpha)
            fused = uf.apply_neutral_protection(
                fused, head_sc, teacher_sc, np_strength
            )
        out[key] = max(fused, key=fused.__getitem__)
    return out


def collect_predictions_equal_weight(rows: list[dict], head_profile: dict,
                                       predict_fn,
                                       neutral_protect_strength: float = 0.5
                                       ) -> dict:
    uf = _uf()
    import numpy as _np
    teacher_scores = uf.load_teacher_scores(rows)
    out = {}
    for row in rows:
        key = (row["dataset"], row["id"], row["condition"])
        teacher_sc = teacher_scores.get(key)
        head_res   = predict_fn(row["features"], head_profile)
        head_sc    = head_res.get("scores")
        if head_sc is None and teacher_sc is None:
            out[key] = None
            continue
        if head_sc is None:
            fused = teacher_sc
        elif teacher_sc is None:
            fused = head_sc
        else:
            p1 = _np.asarray([head_sc[lb]    for lb in LABELS])
            p2 = _np.asarray([teacher_sc[lb] for lb in LABELS])
            avg = (p1 + p2) / 2.0
            fused_d = {lb: float(avg[i]) for i, lb in enumerate(LABELS)}
            fused = uf.apply_neutral_protection(
                fused_d, head_sc, teacher_sc, neutral_protect_strength
            )
        out[key] = max(fused, key=fused.__getitem__)
    return out


# ---------------------------------------------------------------------------
# Per-condition evaluator
# ---------------------------------------------------------------------------

def evaluate_preds(rows: list[dict], preds: dict) -> dict:
    groups: dict = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["id"], row["condition"])
        pred = preds.get(key)
        if pred is None:
            continue
        groups[row["dataset"], row["condition"]].append(
            (row["truth"], pred)
        )
    cells = {}
    for (ds, cond), pairs in sorted(groups.items()):
        cells[f"{ds}/{cond}"] = metrics_from_pairs(pairs)
    mf1s = [c["macro_f1"] for c in cells.values()]
    return {
        "cell_mean_macro_f1": float(np.mean(mf1s)) if mf1s else 0.0,
        "conditions":         cells,
    }


def compare_experiments(rows: list[dict], preds_ref: dict,
                         preds_new: dict) -> dict:
    """Return per-condition delta + CI + McNemar p-value."""
    groups_ref: dict = defaultdict(list)
    groups_new: dict = defaultdict(list)
    for row in rows:
        key = (row["dataset"], row["id"], row["condition"])
        pr, pn = preds_ref.get(key), preds_new.get(key)
        if pr is None or pn is None:
            continue
        cell = f"{row['dataset']}/{row['condition']}"
        groups_ref[cell].append((row["truth"], pr))
        groups_new[cell].append((row["truth"], pn))

    result = {}
    for cell in sorted(groups_ref):
        ref_p  = groups_ref[cell]
        new_p  = groups_new.get(cell, [])
        m_ref  = metrics_from_pairs(ref_p)
        m_new  = metrics_from_pairs(new_p) if new_p else {}
        ci     = bootstrap_ci(new_p) if new_p else (None, None)
        p_val  = mcnemar_p(ref_p, new_p) if len(new_p) == len(ref_p) else None
        result[cell] = {
            "ref_accuracy":    m_ref.get("accuracy"),
            "new_accuracy":    m_new.get("accuracy"),
            "delta_accuracy":  (
                (m_new.get("accuracy") or 0.0)
                - (m_ref.get("accuracy") or 0.0)
            ),
            "ref_macro_f1":    m_ref.get("macro_f1"),
            "new_macro_f1":    m_new.get("macro_f1"),
            "delta_macro_f1":  (
                (m_new.get("macro_f1") or 0.0)
                - (m_ref.get("macro_f1") or 0.0)
            ),
            "accuracy_ci_95":  list(ci),
            "mcnemar_p":       p_val,
            "per_class_new":   m_new.get("per_class", {}),
            "per_class_ref":   m_ref.get("per_class", {}),
        }
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev",  type=Path,
                        default=FROZEN_STUDY / "dev-features.jsonl")
    parser.add_argument("--test", type=Path,
                        default=FROZEN_STUDY / "test-features.jsonl")
    parser.add_argument("--also-test", action="store_true",
                        help="Also evaluate on test-features.jsonl if it exists")
    parser.add_argument(
        "--clean-study-dir", type=Path,
        default=FROZEN_STUDY / "clean-label-study",
    )
    parser.add_argument(
        "--proto-study-dir", type=Path,
        default=FROZEN_STUDY / "proto-head-study",
    )
    parser.add_argument(
        "--fusion-study-dir", type=Path,
        default=FROZEN_STUDY / "uncertainty-fusion-study",
    )
    parser.add_argument("--baseline-head", type=Path,
                        default=FROZEN_STUDY / "head.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs" / "results" / "modular-ablation.json")
    args = parser.parse_args()

    load_split = _cl().load_split

    print("Loading development data …")
    dev_rows = load_split(args.dev)
    print(f"  dev: {len(dev_rows)} rows")

    test_rows = None
    if args.also_test and args.test.exists():
        test_rows = load_split(args.test)
        print(f"  test: {len(test_rows)} rows")

    # ------------------------------------------------------------------ heads
    baseline_profile = json.loads(
        args.baseline_head.read_text(encoding="utf-8")
    )

    # E1a: clean-label exclude
    exclude_path = args.clean_study_dir / "clean-head-exclude.json"
    # E1b: clean-label smooth
    smooth_path  = args.clean_study_dir / "clean-head-smooth.json"
    # E2: proto head
    proto_path   = args.proto_study_dir / "proto-head.json"
    # E3: uncertainty fusion policy (references proto or best clean head)
    fusion_policy_path = args.fusion_study_dir / "uncertainty-fusion-policy.json"
    fusion_rec_path    = args.fusion_study_dir / "recommended.json"

    for label, path in [
        ("E1a (exclude head)", exclude_path),
        ("E1b (smooth head)",  smooth_path),
        ("E2  (proto head)",   proto_path),
        ("E3  (fusion policy)", fusion_policy_path),
    ]:
        if not path.exists():
            print(f"  WARNING: {label} not found at {path} — "
                  "run the upstream fitting scripts first")

    def _load_json(p: Path) -> dict | None:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    profile_e1a = _load_json(exclude_path)
    profile_e1b = _load_json(smooth_path)
    profile_e2  = _load_json(proto_path)
    policy_e3   = _load_json(fusion_policy_path)

    # Determine predict function for E2/E3 head.
    if profile_e2 and profile_e2.get("version") == "light-mer-proto-head-v1":
        predict_e2 = _pt().predict_proto_head
    else:
        predict_e2 = predict_head
        profile_e2 = profile_e2 or baseline_profile

    # For E3, the head is whatever the fusion study used.
    if fusion_rec_path.exists():
        fusion_rec = json.loads(fusion_rec_path.read_text(encoding="utf-8"))
        head_path_e3 = Path(fusion_rec.get("head_path", str(proto_path)))
    else:
        head_path_e3 = proto_path if proto_path.exists() else args.baseline_head
    profile_e3_head = _load_json(head_path_e3) or baseline_profile
    if profile_e3_head.get("version") == "light-mer-proto-head-v1":
        predict_e3 = _pt().predict_proto_head
    else:
        predict_e3 = predict_head

    # -------------------------------------------------------- collect preds
    print("\nCollecting predictions …")

    experiments: dict = {}

    # E0: baseline head, equal-weight fusion with fixed neutral protection.
    print("  E0 (baseline equal-weight fusion) …")
    experiments["E0"] = collect_predictions_equal_weight(
        dev_rows, baseline_profile, predict_head,
        neutral_protect_strength=0.5,
    )

    # E1a
    if profile_e1a:
        print("  E1a (clean-exclude head, equal-weight fusion) …")
        experiments["E1a"] = collect_predictions_equal_weight(
            dev_rows, profile_e1a, predict_head,
            neutral_protect_strength=0.5,
        )

    # E1b
    if profile_e1b:
        print("  E1b (clean-smooth head, equal-weight fusion) …")
        experiments["E1b"] = collect_predictions_equal_weight(
            dev_rows, profile_e1b, predict_head,
            neutral_protect_strength=0.5,
        )

    # E2: proto head + equal-weight fusion (to isolate proto-head contribution)
    print("  E2 (proto head, equal-weight fusion) …")
    experiments["E2"] = collect_predictions_equal_weight(
        dev_rows, profile_e2, predict_e2,
        neutral_protect_strength=0.5,
    )

    # E3: proto head + uncertainty-aware fusion
    if policy_e3:
        print("  E3 (proto head, uncertainty fusion) …")
        experiments["E3"] = collect_predictions_fusion(
            dev_rows, policy_e3, profile_e3_head, predict_e3,
        )

    # -------------------------------------------------------- evaluate
    print("\nEvaluating …")
    results: dict = {}
    for exp_id, preds in experiments.items():
        results[exp_id] = evaluate_preds(dev_rows, preds)

    # -------------------------------------------------------- comparisons
    comparisons: dict = {}
    ref_id = "E0"
    for exp_id in [k for k in experiments if k != ref_id]:
        comparisons[f"{exp_id}_vs_{ref_id}"] = compare_experiments(
            dev_rows, experiments[ref_id], experiments[exp_id]
        )
    # Also compare E3 vs E2 to isolate fusion contribution.
    if "E2" in experiments and "E3" in experiments:
        comparisons["E3_vs_E2"] = compare_experiments(
            dev_rows, experiments["E2"], experiments["E3"]
        )

    # -------------------------------------------------------- optional test
    test_results: dict = {}
    if test_rows:
        print("\nEvaluating on test set …")
        for exp_id, preds in experiments.items():
            # Re-collect on test rows using same profiles/policies.
            if exp_id == "E0":
                tp = collect_predictions_equal_weight(
                    test_rows, baseline_profile, predict_head, 0.5)
            elif exp_id == "E1a" and profile_e1a:
                tp = collect_predictions_equal_weight(
                    test_rows, profile_e1a, predict_head, 0.5)
            elif exp_id == "E1b" and profile_e1b:
                tp = collect_predictions_equal_weight(
                    test_rows, profile_e1b, predict_head, 0.5)
            elif exp_id == "E2":
                tp = collect_predictions_equal_weight(
                    test_rows, profile_e2, predict_e2, 0.5)
            elif exp_id == "E3" and policy_e3:
                tp = collect_predictions_fusion(
                    test_rows, policy_e3, profile_e3_head, predict_e3)
            else:
                continue
            test_results[exp_id] = evaluate_preds(test_rows, tp)

    # -------------------------------------------------------- summary table
    report = {
        "dev": {
            "results":     results,
            "comparisons": comparisons,
        },
        "test": test_results or None,
        "experiment_descriptions": {
            "E0":  "Baseline: original head + equal-weight fusion + fixed neutral protection",
            "E1a": "Module A (exclude): Confident Learning, noisy clips dropped",
            "E1b": "Module A (smooth): Confident Learning, noisy clips label-smoothed α=0.3",
            "E2":  "Module B: RBF-augmented prototype head + equal-weight fusion",
            "E3":  "Module C: prototype head + entropy-weighted uncertainty fusion",
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(args.output, report)
    print(f"\nAblation report → {args.output}")

    # Print summary table.
    print("\n── Dev cell-mean Macro-F1 ───────────────────────────────────")
    for exp_id, res in results.items():
        mf1 = res["cell_mean_macro_f1"]
        delta = ""
        if exp_id != "E0" and "E0" in results:
            d = mf1 - results["E0"]["cell_mean_macro_f1"]
            delta = f"  ({d:+.4f} vs E0)"
        print(f"  {exp_id:5s}  {mf1:.4f}{delta}")

    if test_results:
        print("\n── Test cell-mean Macro-F1 ──────────────────────────────────")
        for exp_id, res in test_results.items():
            print(f"  {exp_id:5s}  {res['cell_mean_macro_f1']:.4f}")

    # Advancement guidance.
    print("\n── Advancement criteria ─────────────────────────────────────")
    _check(comparisons, "E1a_vs_E0", "E1a → E2: Module A (exclude)")
    _check(comparisons, "E1b_vs_E0", "E1b → E2: Module A (smooth)")
    _check(comparisons, "E2_vs_E0",  "E2  → E3: Module B")
    _check(comparisons, "E3_vs_E0",  "Final:    Module C")


def _check(comparisons: dict, key: str, label: str) -> None:
    if key not in comparisons:
        print(f"  {label:40s}  [not available]")
        return
    cond_data = comparisons[key]
    deltas = [v["delta_macro_f1"] for v in cond_data.values()
              if v.get("delta_macro_f1") is not None]
    cis    = [v["accuracy_ci_95"] for v in cond_data.values()
              if v.get("accuracy_ci_95") and None not in v["accuracy_ci_95"]]
    if not deltas:
        print(f"  {label:40s}  [no data]")
        return
    mean_delta = float(np.mean(deltas))
    ci_lo_min  = float(np.min([c[0] for c in cis])) if cis else float("nan")
    # Pass criterion: mean Macro-F1 delta > 0 and CI lower bound not strongly negative.
    passed = mean_delta > 0 and (not cis or ci_lo_min > -0.03)
    status = "PASS ✓" if passed else "needs review"
    print(f"  {label:40s}  mean ΔMacro-F1={mean_delta:+.4f}  "
          f"CI_lo={ci_lo_min:+.4f}  [{status}]")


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
