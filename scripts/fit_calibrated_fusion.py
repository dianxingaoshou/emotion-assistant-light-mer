"""方向 A + D：温度缩放校准 Qwen 输出 + KL 冲突门控路由

方向 A — 温度缩放
    对 Qwen 的 logit 除以温度 T 再做 softmax，消除中性过置信偏向。
    T 在 dev 集上最小化 Qwen 预测的 NLL（不用标签，只修正分布形状）。
    文献：Guo et al., "On Calibration of Modern Neural Networks", ICML 2017.

方向 D — KL 冲突门控
    计算 D = KL(p_head || p_qwen_calib)，当 D > threshold 时
    信任熵更低的那一路（而非等权融合）。
    文献：Han et al., "Trusted Multi-View Classification", ICLR 2021.

Usage（从项目根目录）：
    python -m scripts.fit_calibrated_fusion
    python -m scripts.fit_calibrated_fusion --eval-test
"""

import argparse
import importlib.util
import json
import math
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

LABEL_TO_IDX = {lb: i for i, lb in enumerate(LABELS)}
TEMP_VALUES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
KL_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.00]
ALPHA_E3 = 3.0
NPS_E3 = 0.3


# ---------------------------------------------------------------------------
# Dynamic imports
# ---------------------------------------------------------------------------

def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_pt = None
_uf = None


def pt():
    global _pt
    if _pt is None:
        _pt = _load_mod("fit_proto_head", HERE / "fit_proto_head.py")
    return _pt


def uf():
    global _uf
    if _uf is None:
        _uf = _load_mod("fit_uncertainty_fusion", HERE / "fit_uncertainty_fusion.py")
    return _uf


# ---------------------------------------------------------------------------
# Data loader (allows test/holdout rows)
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> list[dict]:
    CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
    from emotion_assistant.light_mer_head import FEATURE_BLOCKS
    rows = []
    with path.open(encoding="utf-8-sig") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["condition"] not in CONDITIONS or row["truth"] not in LABELS:
                continue
            bl = row.get("baseline", {})
            features = bl.get("head_features", row.get("head_features")) or {}
            clips = {k: np.asarray(v, dtype=np.float64) for k, v in features.items()}
            row = dict(row)
            row["features"] = clips
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Score helpers
# ---------------------------------------------------------------------------

def qwen_scores(row: dict) -> dict | None:
    sc = row.get("baseline", {}).get("scores")
    if not sc:
        return None
    total = sum(sc.get(lb, 0.0) for lb in LABELS)
    if total < 1e-12:
        return None
    return {lb: float(sc.get(lb, 0.0)) / total for lb in LABELS}


def apply_temperature(scores: dict, T: float) -> dict:
    """Re-scale logits by temperature T and re-normalise."""
    if T == 1.0:
        return scores
    # logit approximation: log(p) / T, then softmax
    log_p = np.array([math.log(max(scores[lb], 1e-12)) for lb in LABELS])
    log_p_scaled = log_p / T
    log_p_scaled -= log_p_scaled.max()
    exp_v = np.exp(log_p_scaled)
    exp_v /= exp_v.sum()
    return {lb: float(exp_v[i]) for i, lb in enumerate(LABELS)}


def entropy(scores: dict) -> float:
    p = np.array([scores[lb] for lb in LABELS])
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.dot(p, np.log(p)) / math.log(len(LABELS)))


def kl_div(p: dict, q: dict) -> float:
    """KL(p || q)"""
    val = 0.0
    for lb in LABELS:
        pv = max(p[lb], 1e-12)
        qv = max(q[lb], 1e-12)
        val += pv * math.log(pv / qv)
    return val


# ---------------------------------------------------------------------------
# Fusion variants
# ---------------------------------------------------------------------------

def fuse_entropy_weighted(h: dict, q: dict, alpha: float, nps: float) -> dict:
    return uf().apply_neutral_protection(
        uf().fuse_scores(h, q, alpha), h, q, nps
    )


def fuse_kl_gated(h: dict, q_calib: dict, alpha: float, nps: float,
                  kl_thresh: float) -> dict:
    """When KL(head||qwen) > threshold, route to the lower-entropy source."""
    d = kl_div(h, q_calib)
    if d > kl_thresh:
        # conflict: trust whichever source is more confident
        u_h = entropy(h)
        u_q = entropy(q_calib)
        chosen = h if u_h <= u_q else q_calib
        # still apply neutral protection with a soft blend
        return uf().apply_neutral_protection(chosen, h, q_calib, nps)
    # agreement: use entropy-weighted fusion as normal
    return fuse_entropy_weighted(h, q_calib, alpha, nps)


# ---------------------------------------------------------------------------
# NLL-based temperature search (direction A)
# ---------------------------------------------------------------------------

def fit_temperature(rows: list[dict]) -> float:
    """Find T that minimises mean NLL of Qwen's predictions on dev rows.

    We calibrate against the ground-truth label so T corrects systematic
    over/under-confidence rather than just sharpening.
    """
    best_T, best_nll = 1.0, float("inf")
    for T in TEMP_VALUES:
        nll = 0.0
        n = 0
        for row in rows:
            sc = qwen_scores(row)
            if sc is None:
                continue
            sc_t = apply_temperature(sc, T)
            p_true = max(sc_t[row["truth"]], 1e-12)
            nll -= math.log(p_true)
            n += 1
        if n == 0:
            continue
        mean_nll = nll / n
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_T = T
    return best_T


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def metrics(pairs: list[tuple]) -> dict:
    tot = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1 = [2 * corr[lb] / (tot[lb] + prop[lb])
          if tot[lb] + prop[lb] else 0.0 for lb in LABELS]
    return {
        "n": len(pairs),
        "accuracy": round(sum(corr.values()) / len(pairs), 4),
        "macro_f1": round(sum(f1) / 3, 4),
        "neg_recall": round(corr["negative"] / tot["negative"], 4) if tot["negative"] else None,
        "neu_recall": round(corr["neutral"] / tot["neutral"], 4) if tot["neutral"] else None,
        "pos_recall": round(corr["positive"] / tot["positive"], 4) if tot["positive"] else None,
    }


def cell_mean_mf1(groups: dict) -> float:
    vals = [metrics(p)["macro_f1"] for p in groups.values() if p]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def mcnemar_p(ref: list, new: list) -> float:
    if len(ref) != len(new):
        return 1.0
    b = sum(1 for (t, r), (_, n) in zip(ref, new) if r == t and n != t)
    c = sum(1 for (t, r), (_, n) in zip(ref, new) if r != t and n == t)
    tot = b + c
    if tot == 0:
        return 1.0
    p1 = sum(_comb(tot, k) * 0.5 ** tot for k in range(min(b, c) + 1))
    return round(float(min(1.0, 2 * p1)), 4)


# ---------------------------------------------------------------------------
# Collect per-condition predictions
# ---------------------------------------------------------------------------

def collect(rows, head_profile, predict_fn, T=1.0, kl_thresh=None,
            alpha=ALPHA_E3, nps=NPS_E3):
    groups_pred = defaultdict(list)
    groups_ref  = defaultdict(list)   # (truth, pred) for E3 baseline
    for row in rows:
        q_raw = qwen_scores(row)
        h_res = predict_fn(row["features"], head_profile)
        h_sc  = h_res.get("scores")
        if h_sc is None or q_raw is None:
            continue
        q_calib = apply_temperature(q_raw, T)
        cell = f"{row['dataset']}/{row['condition']}"
        truth = row["truth"]
        # E3 baseline (no calibration, no gating)
        p_e3 = fuse_entropy_weighted(h_sc, q_raw, alpha, nps)
        groups_ref[cell].append((truth, max(p_e3, key=p_e3.__getitem__)))
        # new system
        if kl_thresh is not None:
            p_new = fuse_kl_gated(h_sc, q_calib, alpha, nps, kl_thresh)
        else:
            p_new = fuse_entropy_weighted(h_sc, q_calib, alpha, nps)
        groups_pred[cell].append((truth, max(p_new, key=p_new.__getitem__)))
    return groups_ref, groups_pred


# ---------------------------------------------------------------------------
# Grid search T × kl_thresh on dev
# ---------------------------------------------------------------------------

def grid_search(dev_rows, head_profile, predict_fn):
    # Step 1: find best T
    best_T = fit_temperature(dev_rows)
    print(f"  温度缩放最优 T = {best_T}")

    best_mf1, best_thresh, best_result = -1, None, None

    for kl_thresh in KL_THRESHOLDS:
        _, groups_pred = collect(
            dev_rows, head_profile, predict_fn,
            T=best_T, kl_thresh=kl_thresh
        )
        mf1 = cell_mean_mf1(groups_pred)
        if mf1 > best_mf1:
            best_mf1 = mf1
            best_thresh = kl_thresh
            best_result = {c: metrics(p) for c, p in groups_pred.items()}

    # Also try A-only (T scaling, no gating)
    _, groups_a = collect(dev_rows, head_profile, predict_fn, T=best_T, kl_thresh=None)
    mf1_a = cell_mean_mf1(groups_a)

    return best_T, best_thresh, best_mf1, mf1_a, best_result


# ---------------------------------------------------------------------------
# Evaluation printer
# ---------------------------------------------------------------------------

def print_table(label, groups_ref, groups_pred, rows):
    print(f"\n{'='*60}")
    print(f"系统：{label}")
    print(f"{'条件':<28} {'指标':<8} {'E3基线':>8} {'新系统':>8} {'Δ':>7}")
    print("-" * 65)
    all_ref, all_new = [], []
    for cell in sorted(groups_pred):
        ref_p = groups_ref.get(cell, [])
        new_p = groups_pred.get(cell, [])
        if not new_p:
            continue
        m_ref = metrics(ref_p) if ref_p else {}
        m_new = metrics(new_p)
        all_ref.extend(ref_p)
        all_new.extend(new_p)
        for key in ["accuracy", "macro_f1", "neg_recall", "neu_recall", "pos_recall"]:
            rv = m_ref.get(key)
            nv = m_new.get(key)
            if rv is None or nv is None:
                continue
            d = round(nv - rv, 4)
            sign = "+" if d > 0 else ""
            print(f"  {cell:<26} {key:<10} {rv:>8.4f} {nv:>8.4f} {sign}{d:>6.4f}")
        print()

    mf1_ref = cell_mean_mf1(groups_ref)
    mf1_new = cell_mean_mf1(groups_pred)
    d = round(mf1_new - mf1_ref, 4)
    sign = "+" if d > 0 else ""
    print(f"  {'单元格均值 Macro-F1':<36} {mf1_ref:>8.4f} {mf1_new:>8.4f} {sign}{d:>6.4f}")
    if all_ref and all_new and len(all_ref) == len(all_new):
        p = mcnemar_p(all_ref, all_new)
        print(f"  McNemar p = {p}")


# ---------------------------------------------------------------------------
# Write JSON helper
# ---------------------------------------------------------------------------

def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev",  type=Path, default=FROZEN_STUDY / "dev-features.jsonl")
    parser.add_argument("--test", type=Path, default=FROZEN_STUDY / "test-features.jsonl")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--head", type=Path,
                        default=FROZEN_STUDY / "proto-head-study" / "proto-head.json")
    parser.add_argument("--output-dir", type=Path,
                        default=FROZEN_STUDY / "calibrated-fusion-study")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    head_profile = json.loads(args.head.read_text(encoding="utf-8"))
    predict_fn = pt().predict_proto_head

    print("加载开发集 …")
    dev_rows = load_rows(args.dev)
    print(f"  {len(dev_rows)} 条")

    print("\n方向 A：在开发集上搜索最优温度 T …")
    best_T, best_thresh, best_mf1_ad, mf1_a_only, dev_result = grid_search(
        dev_rows, head_profile, predict_fn
    )
    print(f"  方向 A 单独（仅温度缩放）开发集均值 Macro-F1 = {mf1_a_only:.4f}")
    print(f"  方向 A+D 最优 KL 阈值 = {best_thresh}，开发集均值 Macro-F1 = {best_mf1_ad:.4f}")

    # E3 baseline for comparison
    groups_ref_dev, _ = collect(dev_rows, head_profile, predict_fn, T=1.0, kl_thresh=None)
    mf1_e3_dev = cell_mean_mf1(groups_ref_dev)
    print(f"  E3 基线开发集均值 Macro-F1 = {mf1_e3_dev:.4f}")
    print(f"  方向 A+D 相对 E3 Δ = {best_mf1_ad - mf1_e3_dev:+.4f}")

    # Dev detailed tables
    _, groups_a_dev = collect(dev_rows, head_profile, predict_fn,
                              T=best_T, kl_thresh=None)
    _, groups_ad_dev = collect(dev_rows, head_profile, predict_fn,
                               T=best_T, kl_thresh=best_thresh)
    print_table("方向 A（温度缩放）— 开发集",
                groups_ref_dev, groups_a_dev, dev_rows)
    print_table("方向 A+D（温度缩放 + KL 门控）— 开发集",
                groups_ref_dev, groups_ad_dev, dev_rows)

    # Save policy
    policy = {
        "version": "calibrated-fusion-v1",
        "temperature": best_T,
        "kl_threshold": best_thresh,
        "alpha": ALPHA_E3,
        "neutral_protect_strength": NPS_E3,
        "dev_mf1_e3_baseline": mf1_e3_dev,
        "dev_mf1_a_only": mf1_a_only,
        "dev_mf1_a_plus_d": best_mf1_ad,
        "description": (
            "方向A: Qwen logit 除以温度 T 再 softmax。"
            "方向D: 当 KL(head||qwen_calib) > threshold 时，"
            "信任熵更低的一路而非等权融合。"
        ),
    }
    policy_path = out_dir / "calibrated-fusion-policy.json"
    write_json(policy_path, policy)
    print(f"\n策略已保存 → {policy_path}")

    # Optional test evaluation
    if args.eval_test and args.test.exists():
        print("\n\n加载测试集 …")
        test_rows = load_rows(args.test)
        print(f"  {len(test_rows)} 条")

        groups_ref_test, _ = collect(test_rows, head_profile, predict_fn,
                                     T=1.0, kl_thresh=None)
        _, groups_a_test = collect(test_rows, head_profile, predict_fn,
                                   T=best_T, kl_thresh=None)
        _, groups_ad_test = collect(test_rows, head_profile, predict_fn,
                                    T=best_T, kl_thresh=best_thresh)

        mf1_e3_test  = cell_mean_mf1(groups_ref_test)
        mf1_a_test   = cell_mean_mf1(groups_a_test)
        mf1_ad_test  = cell_mean_mf1(groups_ad_test)
        print(f"\n测试集均值 Macro-F1：E3={mf1_e3_test:.4f}  "
              f"A={mf1_a_test:.4f}  A+D={mf1_ad_test:.4f}")
        print_table("方向 A（温度缩放）— 测试集",
                    groups_ref_test, groups_a_test, test_rows)
        print_table("方向 A+D（温度缩放 + KL 门控）— 测试集",
                    groups_ref_test, groups_ad_test, test_rows)

        test_result = {
            "e3_baseline": mf1_e3_test,
            "a_only": mf1_a_test,
            "a_plus_d": mf1_ad_test,
            "delta_a_vs_e3": round(mf1_a_test - mf1_e3_test, 4),
            "delta_ad_vs_e3": round(mf1_ad_test - mf1_e3_test, 4),
        }
        write_json(out_dir / "calibrated-fusion-test.json", test_result)
        print(f"\n测试集结果已保存 → {out_dir / 'calibrated-fusion-test.json'}")


if __name__ == "__main__":
    main()
