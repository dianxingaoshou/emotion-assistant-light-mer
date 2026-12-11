"""选择性融合：只在 Light-MER 不确定时才让千问介入

当 Light-MER 头的预测熵 H(p_head)/log(3) < threshold 时，
直接使用 Light-MER 头的预测；否则退回 E3 熵加权融合。

这把千问从"等权投票方"变成"高不确定性时的复核方"，
避免千问在 Light-MER 本来就正确的条件下引入噪声。

Usage:
    python scripts/fit_selective_fusion.py
    python scripts/fit_selective_fusion.py --eval-test
"""

import argparse, importlib.util, json, math, sys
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

ENTROPY_THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.00]
ALPHA_E3   = 3.0
NPS_E3     = 0.3


# ---------------------------------------------------------------------------
# dynamic imports
# ---------------------------------------------------------------------------

def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

_pt = _uf = None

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
# data loader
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
# score helpers
# ---------------------------------------------------------------------------

def qwen_scores(row: dict) -> dict | None:
    sc = row.get("baseline", {}).get("scores")
    if not sc:
        return None
    total = sum(sc.get(lb, 0.0) for lb in LABELS)
    if total < 1e-12:
        return None
    return {lb: float(sc.get(lb, 0.0)) / total for lb in LABELS}


def entropy(scores: dict) -> float:
    p = np.array([scores[lb] for lb in LABELS])
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.dot(p, np.log(p)) / math.log(len(LABELS)))


def e3_fuse(h: dict, q: dict) -> dict:
    fused = uf().fuse_scores(h, q, ALPHA_E3)
    return uf().apply_neutral_protection(fused, h, q, NPS_E3)


# ---------------------------------------------------------------------------
# selective fusion: gate on head entropy
# ---------------------------------------------------------------------------

def predict_selective(row: dict, head_profile: dict, predict_fn,
                      entropy_thresh: float) -> str | None:
    h_res = predict_fn(row["features"], head_profile)
    h_sc  = h_res.get("scores")
    if h_sc is None:
        return None

    u_head = entropy(h_sc)

    if u_head < entropy_thresh:
        # Light-MER is confident → use it directly
        return max(h_sc, key=h_sc.__getitem__)

    # Light-MER is uncertain → let Qwen help via E3 fusion
    q_sc = qwen_scores(row)
    if q_sc is None:
        return max(h_sc, key=h_sc.__getitem__)

    fused = e3_fuse(h_sc, q_sc)
    return max(fused, key=fused.__getitem__)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def metrics(pairs: list[tuple]) -> dict:
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1 = [2 * corr[lb] / (tot[lb] + prop[lb])
          if tot[lb] + prop[lb] else 0.0 for lb in LABELS]
    return {
        "n":           len(pairs),
        "accuracy":    round(sum(corr.values()) / len(pairs), 4),
        "macro_f1":    round(sum(f1) / 3, 4),
        "neg_recall":  round(corr["negative"] / tot["negative"], 4) if tot["negative"] else None,
        "neu_recall":  round(corr["neutral"]  / tot["neutral"],  4) if tot["neutral"]  else None,
        "pos_recall":  round(corr["positive"] / tot["positive"], 4) if tot["positive"] else None,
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
# collect predictions for one threshold
# ---------------------------------------------------------------------------

def collect(rows, head_profile, predict_fn, entropy_thresh):
    """Return (groups_e3_baseline, groups_selective) keyed by 'ds/cond'."""
    grp_ref = defaultdict(list)
    grp_new = defaultdict(list)
    for row in rows:
        cell  = f"{row['dataset']}/{row['condition']}"
        truth = row["truth"]

        # E3 baseline
        h_res = predict_fn(row["features"], head_profile)
        h_sc  = h_res.get("scores")
        q_sc  = qwen_scores(row)
        if h_sc is not None and q_sc is not None:
            fused = e3_fuse(h_sc, q_sc)
            grp_ref[cell].append((truth, max(fused, key=fused.__getitem__)))
        elif h_sc is not None:
            grp_ref[cell].append((truth, max(h_sc, key=h_sc.__getitem__)))

        # selective fusion
        pred = predict_selective(row, head_profile, predict_fn, entropy_thresh)
        if pred is not None:
            grp_new[cell].append((truth, pred))

    return grp_ref, grp_new


# ---------------------------------------------------------------------------
# grid search + reporting
# ---------------------------------------------------------------------------

def grid_search(rows, head_profile, predict_fn):
    best_thresh, best_mf1 = None, -1.0
    results = {}
    for t in ENTROPY_THRESHOLDS:
        _, grp = collect(rows, head_profile, predict_fn, t)
        mf1 = cell_mean_mf1(grp)
        # count how many rows used Qwen
        n_qwen = sum(
            1 for row in rows
            if entropy((predict_fn(row["features"], head_profile).get("scores") or
                        {lb: 1/3 for lb in LABELS})) >= t
            and qwen_scores(row) is not None
        )
        results[t] = {"mf1": mf1, "n_qwen_invoked": n_qwen}
        if mf1 > best_mf1:
            best_mf1   = mf1
            best_thresh = t
    return best_thresh, best_mf1, results


def print_table(label, groups_ref, groups_new):
    print(f"\n{'='*62}")
    print(f"系统：{label}")
    mf1_ref = cell_mean_mf1(groups_ref)
    mf1_new = cell_mean_mf1(groups_new)
    d_total = round(mf1_new - mf1_ref, 4)
    sign = "+" if d_total >= 0 else ""
    all_ref, all_new = [], []
    print(f"  {'条件':<26} {'指标':<12} {'E3基线':>8} {'选择融合':>8} {'Δ':>7}")
    print("  " + "-" * 60)
    for cell in sorted(groups_new):
        rp = groups_ref.get(cell, [])
        np_ = groups_new.get(cell, [])
        if not np_ or not rp:
            continue
        mr = metrics(rp)
        mn = metrics(np_)
        all_ref.extend(rp); all_new.extend(np_)
        for key, label_s in [("accuracy","准确率"), ("macro_f1","Macro-F1"),
                              ("neg_recall","负向召回"), ("neu_recall","中性召回"),
                              ("pos_recall","正向召回")]:
            rv = mr.get(key); nv = mn.get(key)
            if rv is None or nv is None:
                continue
            d = round(nv - rv, 4)
            s = "+" if d > 0 else ""
            print(f"  {cell:<26} {label_s:<12} {rv:>8.4f} {nv:>8.4f} {s}{d:>6.4f}")
        print()
    print(f"  {'单元格均值 Macro-F1':<40} {mf1_ref:>8.4f} {mf1_new:>8.4f} {sign}{d_total:>6.4f}")
    if all_ref and all_new and len(all_ref) == len(all_new):
        p = mcnemar_p(all_ref, all_new)
        print(f"  McNemar p = {p}")


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev",  type=Path, default=FROZEN_STUDY / "dev-features.jsonl")
    parser.add_argument("--test", type=Path, default=FROZEN_STUDY / "test-features.jsonl")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--head", type=Path,
                        default=FROZEN_STUDY / "proto-head-study" / "proto-head.json")
    parser.add_argument("--output-dir", type=Path,
                        default=FROZEN_STUDY / "selective-fusion-study")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    head_profile = json.loads(args.head.read_text(encoding="utf-8"))
    predict_fn = pt().predict_proto_head

    print("加载开发集 …")
    dev_rows = load_rows(args.dev)
    print(f"  {len(dev_rows)} 条")

    print("\n在开发集上搜索最优熵阈值 …")
    best_thresh, best_mf1, grid = grid_search(dev_rows, head_profile, predict_fn)

    print(f"\n  {'熵阈值':>8}  {'均值MF1':>8}  {'调用千问条数':>12}")
    print("  " + "-" * 36)
    for t, r in grid.items():
        mark = " <best>" if t == best_thresh else ""
        print(f"  {t:>8.2f}  {r['mf1']:>8.4f}  {r['n_qwen_invoked']:>12d}{mark}")

    # E3 baseline for reference
    grp_ref, _ = collect(dev_rows, head_profile, predict_fn, 0.0)  # thresh=0 → always fuse
    mf1_e3 = cell_mean_mf1(grp_ref)
    # Light-MER only (thresh=1.0 → never fuse)
    _, grp_lm = collect(dev_rows, head_profile, predict_fn, 1.01)
    mf1_lm = cell_mean_mf1(grp_lm)

    print(f"\n  Light-MER 单独         均值 Macro-F1 = {mf1_lm:.4f}")
    print(f"  E3 基线（总是融合）     均值 Macro-F1 = {mf1_e3:.4f}")
    print(f"  选择性融合（阈值={best_thresh}） 均值 Macro-F1 = {best_mf1:.4f}  Δ vs E3 = {best_mf1 - mf1_e3:+.4f}")

    grp_ref_dev, grp_sel_dev = collect(dev_rows, head_profile, predict_fn, best_thresh)
    print_table(f"选择性融合 entropy_thresh={best_thresh} — 开发集",
                grp_ref_dev, grp_sel_dev)

    policy = {
        "version": "selective-fusion-v1",
        "entropy_threshold": best_thresh,
        "alpha": ALPHA_E3,
        "neutral_protect_strength": NPS_E3,
        "dev_mf1_light_mer_only": mf1_lm,
        "dev_mf1_e3_always_fuse": mf1_e3,
        "dev_mf1_selective":      best_mf1,
        "delta_vs_e3":            round(best_mf1 - mf1_e3, 4),
        "grid": {str(t): r for t, r in grid.items()},
        "description": (
            f"当 Light-MER 头预测熵 H/log(3) < {best_thresh} 时直接使用 Light-MER 预测，"
            f"否则使用 E3 熵加权融合（alpha={ALPHA_E3}, nps={NPS_E3}）。"
        ),
    }
    policy_path = out_dir / "selective-fusion-policy.json"
    write_json(policy_path, policy)
    print(f"\n策略已保存 → {policy_path}")

    if args.eval_test and args.test.exists():
        print("\n\n加载测试集 …")
        test_rows = load_rows(args.test)
        print(f"  {len(test_rows)} 条")

        grp_ref_tst, grp_lm_tst  = collect(test_rows, head_profile, predict_fn, 1.01)
        _,            grp_sel_tst = collect(test_rows, head_profile, predict_fn, best_thresh)

        mf1_e3_tst  = cell_mean_mf1(grp_ref_tst)
        mf1_lm_tst  = cell_mean_mf1(grp_lm_tst)
        mf1_sel_tst = cell_mean_mf1(grp_sel_tst)

        print(f"\n  Light-MER 单独         测试集均值 Macro-F1 = {mf1_lm_tst:.4f}")
        print(f"  E3（总是融合）         测试集均值 Macro-F1 = {mf1_e3_tst:.4f}")
        print(f"  选择性融合（阈值={best_thresh}） 测试集均值 Macro-F1 = {mf1_sel_tst:.4f}  Δ vs E3 = {mf1_sel_tst - mf1_e3_tst:+.4f}  Δ vs LM = {mf1_sel_tst - mf1_lm_tst:+.4f}")

        print_table(f"选择性融合 entropy_thresh={best_thresh} — 测试集",
                    grp_ref_tst, grp_sel_tst)

        write_json(out_dir / "selective-fusion-test.json", {
            "entropy_threshold":    best_thresh,
            "mf1_light_mer_only":   mf1_lm_tst,
            "mf1_e3_always_fuse":   mf1_e3_tst,
            "mf1_selective":        mf1_sel_tst,
            "delta_vs_e3":          round(mf1_sel_tst - mf1_e3_tst, 4),
            "delta_vs_light_mer":   round(mf1_sel_tst - mf1_lm_tst, 4),
        })
        print(f"测试集结果已保存 → {out_dir / 'selective-fusion-test.json'}")


if __name__ == "__main__":
    main()
