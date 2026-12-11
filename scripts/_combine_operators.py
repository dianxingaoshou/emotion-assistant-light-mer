"""Compare zero-parameter combination operators for the two experts.

Motivation: E0's arithmetic mean is mode-seeking - averaging two distributions puts extra
mass on the middle class, which shows up as neutral over-prediction (precision .2781 vs
recall .4773). A geometric mean penalises classes that either expert rates low, so it may
undo that without introducing any parameter to estimate. No parameters means no
selection-overfitting, which is what killed the gate, routing, per-condition heads and
the class-prior calibration.

Operators compared (all parameter-free, all normalised to a distribution):
    arithmetic   P = (p + q)/2
    geometric    P ∝ sqrt(p q)
    logit mean   P = softmax((logit p + logit q)/2)
    max          P ∝ max(p, q) elementwise
    power mean   P ∝ ((p^r + q^r)/2)^(1/r)  for r = 0.5, 2, 4   (r=1 is arithmetic)

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_combine_operators.py
"""
import json, sys
from pathlib import Path
from collections import Counter
from math import comb as Ccomb

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS, predict_head

STUDY = T.STUDY
CONDS = ("complete", "no_audio", "no_text", "no_visual")
IDX = {lb: i for i, lb in enumerate(LABELS)}
UNIFORM = np.asarray([1 / 3] * 3)
EPS = 1e-9


def load_rows(name):
    rows, seen = [], set()
    for line in (STUDY / name).open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["dataset"], r["id"], r["condition"])
        if k in seen or r["condition"] not in CONDS or r["truth"] not in LABELS:
            continue
        seen.add(k)
        feats = r.get("baseline", {}).get("head_features") or {}
        r["features"] = {fk: np.asarray(fv, dtype=np.float64) for fk, fv in feats.items()}
        raw = r.get("baseline", {}).get("scores")
        tot = sum(raw.values()) if raw else 0.0
        r["pq"] = (np.asarray([float(raw.get(lb, 0.0)) / tot for lb in LABELS])
                   if raw and tot > 1e-12 else UNIFORM.copy())
        rows.append(r)
    return rows


def full_metrics(gold, pred):
    n = len(gold)
    tp, pc, gc = Counter(), Counter(pred), Counter(gold)
    for g, p in zip(gold, pred):
        if g == p:
            tp[g] += 1
    prec = [tp[i] / pc[i] if pc[i] else 0.0 for i in range(3)]
    rec = [tp[i] / gc[i] if gc[i] else 0.0 for i in range(3)]
    f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0
          for i in range(3)]
    return {"n": n, "acc": sum(tp.values()) / n, "precision": sum(prec) / 3,
            "recall": sum(rec) / 3, "macro_f1": sum(f1) / 3,
            "per_class": {LABELS[i]: {"p": prec[i], "r": rec[i], "f1": f1[i]}
                          for i in range(3)}}


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "a_only": 0, "b_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(Ccomb(n, i) for i in range(k + 1)) / 2 ** n)),
            "a_only": b01, "b_only": b10}


def norm(x):
    x = np.clip(np.asarray(x, dtype=np.float64), EPS, 1.0)
    return x / x.sum()


def arith(p, q, r=None):
    return norm(0.5 * p + 0.5 * q)


def geom(p, q, r=None):
    return norm(np.sqrt(np.clip(p, EPS, 1) * np.clip(q, EPS, 1)))


def logit_mean(p, q, r=None):
    lp = np.log(np.clip(p, EPS, 1)) - np.log(np.clip(1 - p, EPS, 1))
    lq = np.log(np.clip(q, EPS, 1)) - np.log(np.clip(1 - q, EPS, 1))
    z = 0.5 * lp + 0.5 * lq
    z -= z.max()
    return norm(np.exp(z))


def elemmax(p, q, r=None):
    return norm(np.maximum(p, q))


def powmean(r):
    def f(p, q, _=None):
        return norm(np.power(0.5 * np.power(np.clip(p, EPS, 1), r)
                             + 0.5 * np.power(np.clip(q, EPS, 1), r), 1.0 / r))
    return f


OPS = {
    "算术平均 0.5/0.5（E0）": arith,
    "几何平均": geom,
    "logit 平均": logit_mean,
    "逐元素取最大": elemmax,
    "幂平均 r=0.5": powmean(0.5),
    "幂平均 r=2": powmean(2.0),
    "幂平均 r=4": powmean(4.0),
}


def evaluate(rows, tag):
    y = [IDX[r["truth"]] for r in rows]
    print(f"\n=== {tag} (n={len(rows)}) ===")
    print(f"  {'operator':<26}{'MF1':>9}{'acc':>9}{'P':>9}{'R':>9}   neutral P/R")
    print("  " + "-" * 76)
    res, preds = {}, {}
    for name, fn in OPS.items():
        p = [int(np.argmax(fn(r["plm"], r["pq"]))) for r in rows]
        m = full_metrics(y, p)
        res[name] = m
        preds[name] = p
        c = m["per_class"]["neutral"]
        print(f"  {name:<26}{m['macro_f1']:>9.4f}{m['acc']:>9.4f}{m['precision']:>9.4f}"
              f"{m['recall']:>9.4f}   {c['p']:.3f}/{c['r']:.3f}")
    base = preds["算术平均 0.5/0.5（E0）"]
    print("\n  --- McNemar vs 算术平均 ---")
    for name, p in preds.items():
        if name.startswith("算术"):
            continue
        r_ = mcnemar(list(zip(y, p)), list(zip(y, base)))
        print(f"    {name:<26} p={r_['p']:.4f} (+{r_['a_only']}/-{r_['b_only']})")
    return res, preds, y


# ------------------------------------------------------------------ data
head = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
test_rows = load_rows("test-expanded-features-full.jsonl")
dev_rows = load_rows("dev-features.jsonl")
orig_rows = load_rows("train-features.jsonl")
test_src = {(r["dataset"], r["source"]) for r in test_rows}
dev_src = {(r["dataset"], r["source"]) for r in dev_rows}
pool = [r for r in orig_rows
        if (r["dataset"], r["source"]) not in test_src
        and (r["dataset"], r["source"]) not in dev_src]

z = np.load(STUDY / "oof-lm-scores.npz", allow_pickle=True)
oof = {tuple(k): v for k, v in zip(z["keys"].tolist(), z["scores"].tolist())}
for r in pool:
    s = oof[(r["dataset"], r["id"], r["condition"])]
    r["plm"] = np.asarray([s[lb] for lb in LABELS])
for r in test_rows:
    s = predict_head(r["features"], head)["scores"]
    r["plm"] = np.asarray([s[lb] for lb in LABELS])

pool_res, pool_pred, y_pool = evaluate(pool, "pool, 1,120 rows out-of-fold")
test_res, test_pred, y_test = evaluate(test_rows, "test, 400 rows")

print("\n=== per condition, test set (MF1) ===")
print(f"  {'operator':<26}" + "".join(f"{c:>12}" for c in CONDS))
print("  " + "-" * 76)
for name in OPS:
    line = f"  {name:<26}"
    for cond in CONDS:
        idx = [i for i, r in enumerate(test_rows) if r["condition"] == cond]
        m = full_metrics([y_test[i] for i in idx],
                         [test_pred[name][i] for i in idx])["macro_f1"]
        line += f"{m:>12.4f}"
    print(line)

out = {
    "pool": {k: v for k, v in pool_res.items()},
    "test": {k: v for k, v in test_res.items()},
    "test_per_condition": {
        name: {cond: full_metrics(
            [y_test[i] for i, r in enumerate(test_rows) if r["condition"] == cond],
            [test_pred[name][i] for i, r in enumerate(test_rows) if r["condition"] == cond]
        )["macro_f1"] for cond in CONDS} for name in OPS},
    "test_mcnemar_vs_arith": {
        name: mcnemar(list(zip(y_test, test_pred[name])),
                      list(zip(y_test, test_pred["算术平均 0.5/0.5（E0）"])))
        for name in OPS if not name.startswith("算术")},
}
p = ROOT / "docs/results/combination-operators.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
