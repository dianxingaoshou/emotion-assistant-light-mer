"""矩阵缩放分类头（Matrix Scaling）：在千问输出上重新学习 3-class 边界

等价于"只更新千问最后分类层"的轻量实现：
  new_logits = W @ log_softmax(qwen_scores) + b
  W: 3×3，b: 3，共 12 个参数，用 CH-SIMS 训练集监督训练。

相比温度缩放（1 参数）：
  - 可以学习类间重新映射（负向↔中性 边界校正）
  - 仍然冻结所有千问主体参数，不需要重跑千问推理

文献：
  Guo et al., "On Calibration of Modern Neural Networks", ICML 2017
  Kull et al., "Beyond temperature scaling: Obtaining well-calibrated
    multiclass probabilities with Dirichlet calibration", NeurIPS 2019

Usage（从项目根目录）：
    python scripts/fit_qwen_matrix_head.py
    python scripts/fit_qwen_matrix_head.py --eval-test
"""

import argparse, json, math, sys
from collections import Counter, defaultdict
from math import comb as _comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RELEASE = ROOT / ".runtime" / "publish" / "qwen-review-guard-release"
FROZEN_STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
sys.path.insert(0, str(RELEASE))

from emotion_assistant.light_mer_head import LABELS

LABEL_TO_IDX = {lb: i for i, lb in enumerate(LABELS)}
LR_VALUES    = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3]
REG_VALUES   = [0.0, 1e-3, 1e-2, 0.1]
MAX_ITER     = 2000
ALPHA_E3     = 3.0
NPS_E3       = 0.3


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def load_rows(path: Path) -> list[dict]:
    CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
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
            clips = {}
            for k, v in features.items():
                clips[k] = np.asarray(v, dtype=np.float64)
            row = dict(row)
            row["features"] = clips
            rows.append(row)
    return rows


def qwen_logits(row: dict) -> np.ndarray | None:
    """Return log-softmax of Qwen scores as a 3-vector (logit space)."""
    sc = row.get("baseline", {}).get("scores")
    if not sc:
        return None
    p = np.array([float(sc.get(lb, 1e-12)) for lb in LABELS], dtype=np.float64)
    p = np.clip(p, 1e-12, 1.0)
    p /= p.sum()
    return np.log(p)   # log-probability as logit input


# ---------------------------------------------------------------------------
# Matrix scaling head (numpy only, gradient descent)
# ---------------------------------------------------------------------------

class MatrixScalingHead:
    """
    new_logits = W @ log_p_qwen + b
    Parameters: W (3×3), b (3,)  — 12 total.
    Trained with softmax cross-entropy + L2 regularisation on W.
    """

    def __init__(self):
        self.W = np.eye(3, dtype=np.float64)        # start as identity
        self.b = np.zeros(3, dtype=np.float64)

    def forward(self, log_p: np.ndarray) -> np.ndarray:
        """Return softmax probabilities for a single sample."""
        z = self.W @ log_p + self.b
        z -= z.max()
        e = np.exp(z)
        return e / e.sum()

    def predict(self, log_p: np.ndarray) -> str:
        return LABELS[int(np.argmax(self.forward(log_p)))]

    def scores_dict(self, log_p: np.ndarray) -> dict:
        p = self.forward(log_p)
        return {lb: float(p[i]) for i, lb in enumerate(LABELS)}

    def fit(self, X: np.ndarray, y: np.ndarray,
            lr: float = 0.01, reg: float = 0.01,
            max_iter: int = MAX_ITER) -> float:
        """
        X: (N, 3) log-probs from Qwen
        y: (N,)   integer class labels
        Returns final train cross-entropy loss.
        """
        n = len(y)
        for _ in range(max_iter):
            # forward
            Z = X @ self.W.T + self.b          # (N, 3)
            Z -= Z.max(axis=1, keepdims=True)
            E = np.exp(Z)
            P = E / E.sum(axis=1, keepdims=True)   # (N, 3)

            # loss gradient
            dL = P.copy()
            dL[np.arange(n), y] -= 1.0
            dL /= n

            # gradients
            dW = dL.T @ X + reg * self.W       # (3, 3)
            db = dL.sum(axis=0)                # (3,)

            self.W -= lr * dW
            self.b -= lr * db

        # final loss
        Z = X @ self.W.T + self.b
        Z -= Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        P = E / E.sum(axis=1, keepdims=True)
        ce = -np.mean(np.log(np.clip(P[np.arange(n), y], 1e-12, 1.0)))
        return float(ce)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def metrics(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1   = [2 * corr[lb] / (tot[lb] + prop[lb])
            if tot[lb] + prop[lb] else 0.0 for lb in LABELS]
    return {
        "n":          len(pairs),
        "accuracy":   round(sum(corr.values()) / len(pairs), 4),
        "macro_f1":   round(sum(f1) / 3, 4),
        "neg_recall": round(corr["negative"] / tot["negative"], 4) if tot["negative"] else None,
        "neu_recall": round(corr["neutral"]  / tot["neutral"],  4) if tot["neutral"]  else None,
        "pos_recall": round(corr["positive"] / tot["positive"], 4) if tot["positive"] else None,
    }


def cell_mean_mf1(groups):
    vals = [metrics(p)["macro_f1"] for p in groups.values() if p]
    return round(float(np.mean(vals)), 4) if vals else 0.0


def mcnemar_p(ref, new):
    if len(ref) != len(new):
        return 1.0
    b = sum(1 for (t, r), (_, n) in zip(ref, new) if r == t  and n != t)
    c = sum(1 for (t, r), (_, n) in zip(ref, new) if r != t  and n == t)
    tot = b + c
    if tot == 0:
        return 1.0
    p1 = sum(_comb(tot, k) * 0.5 ** tot for k in range(min(b, c) + 1))
    return round(float(min(1.0, 2 * p1)), 4)


# ---------------------------------------------------------------------------
# Fusion helpers (reuse from fit_uncertainty_fusion)
# ---------------------------------------------------------------------------

def _load_uf():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fit_uncertainty_fusion", HERE / "fit_uncertainty_fusion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

_uf = None
def uf():
    global _uf
    if _uf is None:
        _uf = _load_uf()
    return _uf


def _load_pt():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "fit_proto_head", HERE / "fit_proto_head.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

_pt = None
def pt():
    global _pt
    if _pt is None:
        _pt = _load_pt()
    return _pt


def fuse_with_matrix_head(row, head_profile, predict_fn, matrix_head,
                           alpha=ALPHA_E3, nps=NPS_E3):
    """E3 fusion but replace raw Qwen scores with matrix-scaled scores."""
    h_res = predict_fn(row["features"], head_profile)
    h_sc  = h_res.get("scores")
    log_p = qwen_logits(row)
    if h_sc is None or log_p is None:
        return None
    q_calib = matrix_head.scores_dict(log_p)
    fused   = uf().fuse_scores(h_sc, q_calib, alpha)
    fused   = uf().apply_neutral_protection(fused, h_sc, q_calib, nps)
    return max(fused, key=fused.__getitem__)


def fuse_e3_raw(row, head_profile, predict_fn, alpha=ALPHA_E3, nps=NPS_E3):
    """Standard E3 for baseline comparison."""
    h_res = predict_fn(row["features"], head_profile)
    h_sc  = h_res.get("scores")
    q_sc  = row.get("baseline", {}).get("scores")
    if h_sc is None or not q_sc:
        return None
    total = sum(q_sc.get(lb, 0) for lb in LABELS)
    if total < 1e-12:
        return None
    q_norm = {lb: float(q_sc.get(lb, 0)) / total for lb in LABELS}
    fused = uf().fuse_scores(h_sc, q_norm, alpha)
    fused = uf().apply_neutral_protection(fused, h_sc, q_norm, nps)
    return max(fused, key=fused.__getitem__)


# ---------------------------------------------------------------------------
# Collect per-condition predictions
# ---------------------------------------------------------------------------

def collect(rows, head_profile, predict_fn, matrix_head):
    grp_ref = defaultdict(list)
    grp_new = defaultdict(list)
    for row in rows:
        cell  = f"{row['dataset']}/{row['condition']}"
        truth = row["truth"]
        p_e3 = fuse_e3_raw(row, head_profile, predict_fn)
        if p_e3:
            grp_ref[cell].append((truth, p_e3))
        p_new = fuse_with_matrix_head(row, head_profile, predict_fn, matrix_head)
        if p_new:
            grp_new[cell].append((truth, p_new))
    return grp_ref, grp_new


# ---------------------------------------------------------------------------
# Grid search lr × reg
# ---------------------------------------------------------------------------

def grid_search_head(train_rows, dev_rows, head_profile, predict_fn):
    # Build train arrays
    X_tr, y_tr = [], []
    for row in train_rows:
        lp = qwen_logits(row)
        if lp is None:
            continue
        X_tr.append(lp)
        y_tr.append(LABEL_TO_IDX[row["truth"]])
    X_tr = np.array(X_tr)
    y_tr = np.array(y_tr)
    print(f"  训练样本 {len(X_tr)} 条（有千问得分）")

    best_mf1, best_lr, best_reg, best_head = -1, None, None, None

    for lr in LR_VALUES:
        for reg in REG_VALUES:
            head = MatrixScalingHead()
            head.fit(X_tr, y_tr, lr=lr, reg=reg)
            _, grp = collect(dev_rows, head_profile, predict_fn, head)
            mf1 = cell_mean_mf1(grp)
            if mf1 > best_mf1:
                best_mf1 = mf1
                best_lr  = lr
                best_reg = reg
                best_head = head

    return best_head, best_lr, best_reg, best_mf1


# ---------------------------------------------------------------------------
# Print table
# ---------------------------------------------------------------------------

def print_table(label, groups_ref, groups_new):
    print(f"\n{'='*62}")
    print(f"系统：{label}")
    mf1_ref = cell_mean_mf1(groups_ref)
    mf1_new = cell_mean_mf1(groups_new)
    d_total = round(mf1_new - mf1_ref, 4)
    sign = "+" if d_total >= 0 else ""
    all_ref, all_new = [], []
    print(f"  {'条件':<26} {'指标':<12} {'E3基线':>8} {'矩阵缩放':>8} {'Δ':>7}")
    print("  " + "-" * 60)
    for cell in sorted(groups_new):
        rp = groups_ref.get(cell, [])
        np_ = groups_new.get(cell, [])
        if not np_ or not rp:
            continue
        mr = metrics(rp)
        mn = metrics(np_)
        all_ref.extend(rp)
        all_new.extend(np_)
        for key, lbl in [("accuracy","准确率"), ("macro_f1","Macro-F1"),
                         ("neg_recall","负向召回"), ("neu_recall","中性召回"),
                         ("pos_recall","正向召回")]:
            rv = mr.get(key); nv = mn.get(key)
            if rv is None or nv is None:
                continue
            d = round(nv - rv, 4)
            s = "+" if d > 0 else ""
            print(f"  {cell:<26} {lbl:<12} {rv:>8.4f} {nv:>8.4f} {s}{d:>6.4f}")
        print()
    print(f"  {'单元格均值 Macro-F1':<40} {mf1_ref:>8.4f} {mf1_new:>8.4f} {sign}{d_total:>6.4f}")
    if all_ref and all_new and len(all_ref) == len(all_new):
        p = mcnemar_p(all_ref, all_new)
        print(f"  McNemar p = {p}")


# ---------------------------------------------------------------------------
# Save / load helpers
# ---------------------------------------------------------------------------

def write_json(path, obj):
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
    parser.add_argument("--train", type=Path,
                        default=FROZEN_STUDY / "train-features.jsonl")
    parser.add_argument("--dev",   type=Path,
                        default=FROZEN_STUDY / "dev-features.jsonl")
    parser.add_argument("--test",  type=Path,
                        default=FROZEN_STUDY / "test-features.jsonl")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--head",  type=Path,
                        default=FROZEN_STUDY / "proto-head-study" / "proto-head.json")
    parser.add_argument("--output-dir", type=Path,
                        default=FROZEN_STUDY / "matrix-head-study")
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    head_profile = json.loads(args.head.read_text(encoding="utf-8"))
    predict_fn   = pt().predict_proto_head

    print("加载数据 ...")
    train_rows = load_rows(args.train)
    dev_rows   = load_rows(args.dev)
    print(f"  train={len(train_rows)}  dev={len(dev_rows)}")

    # E3 baseline on dev
    grp_e3_ref, _ = collect(dev_rows, head_profile, predict_fn, MatrixScalingHead())
    # (identity W gives same as raw scores, used only for structure)
    # Actually compute E3 baseline directly:
    grp_e3_dev = defaultdict(list)
    for row in dev_rows:
        cell  = f"{row['dataset']}/{row['condition']}"
        p = fuse_e3_raw(row, head_profile, predict_fn)
        if p:
            grp_e3_dev[cell].append((row["truth"], p))
    mf1_e3_dev = cell_mean_mf1(grp_e3_dev)
    print(f"\nE3 基线开发集均值 Macro-F1 = {mf1_e3_dev:.4f}")

    print("\n网格搜索 lr x reg ...")
    best_head, best_lr, best_reg, best_mf1_dev = grid_search_head(
        train_rows, dev_rows, head_profile, predict_fn)

    print(f"  最优 lr={best_lr}  reg={best_reg}")
    print(f"  开发集均值 Macro-F1 = {best_mf1_dev:.4f}  "
          f"vs E3 基线 {mf1_e3_dev:.4f}  "
          f"Δ={best_mf1_dev - mf1_e3_dev:+.4f}")

    grp_ref_dev, grp_new_dev = collect(dev_rows, head_profile, predict_fn, best_head)
    print_table(f"矩阵缩放头（lr={best_lr}, reg={best_reg}）— 开发集",
                grp_ref_dev, grp_new_dev)

    # Save policy
    policy = {
        "version": "matrix-scaling-head-v1",
        "W": best_head.W.tolist(),
        "b": best_head.b.tolist(),
        "best_lr":  best_lr,
        "best_reg": best_reg,
        "dev_mf1_e3_baseline": mf1_e3_dev,
        "dev_mf1_matrix_head": best_mf1_dev,
        "delta_vs_e3": round(best_mf1_dev - mf1_e3_dev, 4),
        "description": (
            "矩阵缩放：new_logits = W @ log_p_qwen + b，"
            "W(3×3)+b(3)共12参数，在CH-SIMS训练集上监督训练，"
            "冻结千问全部主体参数。"
        ),
    }
    policy_path = out_dir / "matrix-head-policy.json"
    write_json(policy_path, policy)
    print(f"\n策略已保存 -> {policy_path}")

    if args.eval_test and args.test.exists():
        print("\n加载测试集 ...")
        test_rows = load_rows(args.test)
        print(f"  {len(test_rows)} 条")

        grp_e3_tst = defaultdict(list)
        for row in test_rows:
            cell = f"{row['dataset']}/{row['condition']}"
            p = fuse_e3_raw(row, head_profile, predict_fn)
            if p:
                grp_e3_tst[cell].append((row["truth"], p))
        mf1_e3_tst = cell_mean_mf1(grp_e3_tst)

        grp_ref_tst, grp_new_tst = collect(
            test_rows, head_profile, predict_fn, best_head)
        mf1_new_tst = cell_mean_mf1(grp_new_tst)

        print(f"\n  测试集 E3 基线 Macro-F1 = {mf1_e3_tst:.4f}")
        print(f"  测试集矩阵缩放 Macro-F1 = {mf1_new_tst:.4f}  "
              f"Δ = {mf1_new_tst - mf1_e3_tst:+.4f}")

        print_table(f"矩阵缩放头（lr={best_lr}, reg={best_reg}）— 测试集",
                    grp_ref_tst, grp_new_tst)

        write_json(out_dir / "matrix-head-test.json", {
            "lr": best_lr, "reg": best_reg,
            "mf1_e3_test":    mf1_e3_tst,
            "mf1_matrix_test": mf1_new_tst,
            "delta_vs_e3":    round(mf1_new_tst - mf1_e3_tst, 4),
        })
        print(f"测试集结果已保存 -> {out_dir / 'matrix-head-test.json'}")


if __name__ == "__main__":
    main()
