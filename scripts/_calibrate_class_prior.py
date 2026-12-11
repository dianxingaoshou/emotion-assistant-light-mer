"""Class-prior correction on top of E0.

Why this is the right next move: E0's per-class table shows the decision boundary is
biased, not the representation. Negative precision .7222 but recall only .4946; neutral
precision .2781 (over-predicted). Averaging two probability vectors is mode-seeking — it
pulls mass toward the middle class. A two-parameter log-prior correction

    P' ∝ P * exp(b),   b = (b_neg, b_neu, b_pos),  b_pos fixed at 0

is the standard fix and introduces only 2 degrees of freedom, so it does not reopen the
overfitting problem that killed the gate / routing / per-condition heads.

Selection is nested and source-grouped: b is chosen inside each outer fold and applied to
the held-out fold, so the pool number is an unbiased estimate of the *procedure*.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_calibrate_class_prior.py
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
UNIFORM = {lb: 1 / 3 for lb in LABELS}
SEED = 20261211
OUTER = 5
GRID_NEG = np.round(np.arange(-1.0, 1.01, 0.1), 2)
GRID_NEU = np.round(np.arange(-1.5, 0.51, 0.1), 2)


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
        r["pq"] = ({lb: float(raw.get(lb, 0.0)) / tot for lb in LABELS}
                   if raw and tot > 1e-12 else None)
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
        return {"p": 1.0, "cal_only": 0, "e0_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(Ccomb(n, i) for i in range(k + 1)) / 2 ** n)),
            "cal_only": b01, "e0_only": b10}


def fuse(r):
    p, q = r["plm"], r["pq"] or UNIFORM
    return np.asarray([0.5 * p[lb] + 0.5 * q[lb] for lb in LABELS])


def apply_bias(p, b):
    z = np.log(np.clip(p, 1e-12, 1.0)) + np.asarray(b)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def predict_with(rows, func, b=(0.0, 0.0, 0.0)):
    return np.asarray([int(np.argmax(apply_bias(func(r), b))) for r in rows])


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
    r["plm"] = oof[(r["dataset"], r["id"], r["condition"])]
for r in test_rows:
    r["plm"] = predict_head(r["features"], head)["scores"]
print(f"pool {len(pool)} | test {len(test_rows)}")


def folds_of(rows, k, seed):
    gs = sorted({(r["dataset"], r["source"]) for r in rows})
    order = np.random.default_rng(seed).permutation(len(gs))
    return {gs[i]: int(order[i]) % k for i in range(len(gs))}


def best_bias(rows):
    y = [IDX[r["truth"]] for r in rows]
    P = [fuse(r) for r in rows]
    best = (-1.0, (0.0, 0.0, 0.0))
    for b_neg in GRID_NEG:
        for b_neu in GRID_NEU:
            b = (b_neg, b_neu, 0.0)
            pred = [int(np.argmax(apply_bias(p, b))) for p in P]
            m = full_metrics(y, pred)["macro_f1"]
            if m > best[0]:
                best = (m, b)
    return best


# ------------------------------------------------------------------ pool: nested
print("\n=== pool: nested source-grouped CV (bias chosen inside each outer fold) ===")
fold = folds_of(pool, OUTER, SEED)
fid = np.array([fold[(r["dataset"], r["source"])] for r in pool])
pred_cal = np.full(len(pool), -1)
picks = []
for f in range(OUTER):
    te, tr = fid == f, fid != f
    if tr.sum() < 20 or te.sum() == 0:
        continue
    m, b = best_bias([r for i, r in enumerate(pool) if tr[i]])
    picks.append((tuple(float(x) for x in b), m))
    for i in np.where(te)[0]:
        pred_cal[i] = int(np.argmax(apply_bias(fuse(pool[i]), b)))

y_pool = np.asarray([IDX[r["truth"]] for r in pool])
pred_e0 = predict_with(pool, fuse)
keep = pred_cal >= 0
print(f"  bias picked per fold: "
      + " | ".join(f"(neg {b[0]:+.1f}, neu {b[1]:+.1f}) in-fold MF1 {m:.4f}"
                   for b, m in picks))
m_e0 = full_metrics(y_pool[keep].tolist(), pred_e0[keep].tolist())
m_cal = full_metrics(y_pool[keep].tolist(), pred_cal[keep].tolist())
print(f"  {'':<16}{'MF1':>9}{'acc':>9}{'P':>9}{'R':>9}")
for tag, m in (("E0", m_e0), ("E0 + 类先验校准", m_cal)):
    print(f"  {tag:<16}{m['macro_f1']:>9.4f}{m['acc']:>9.4f}{m['precision']:>9.4f}"
          f"{m['recall']:>9.4f}")
r = mcnemar(list(zip(y_pool[keep].tolist(), pred_cal[keep].tolist())),
            list(zip(y_pool[keep].tolist(), pred_e0[keep].tolist())))
print(f"  McNemar p={r['p']:.4f} (+{r['cal_only']}/-{r['e0_only']})")

print("\n  --- per condition (pool) ---")
for cond in CONDS:
    idx = [i for i, r_ in enumerate(pool) if r_["condition"] == cond and pred_cal[i] >= 0]
    if not idx:
        continue
    g = y_pool[idx].tolist()
    a = full_metrics(g, pred_e0[idx].tolist())["macro_f1"]
    b_ = full_metrics(g, pred_cal[idx].tolist())["macro_f1"]
    print(f"  {cond:<11}{a:>9.4f}{b_:>9.4f}{b_ - a:>+9.4f}")

# ------------------------------------------------------------------ full-pool bias
m_full, b_full = best_bias(pool)
print(f"\n=== bias selected on the whole pool: (neg {b_full[0]:+.2f}, "
      f"neu {b_full[1]:+.2f})  in-sample MF1 {m_full:.4f} ===")

# ------------------------------------------------------------------ test
print("\n=== 400-row expanded test set ===")
yt = np.asarray([IDX[r["truth"]] for r in test_rows])
pt_e0 = predict_with(test_rows, fuse)
pt_cal = predict_with(test_rows, fuse, b_full)
print(f"  {'':<18}{'MF1':>9}{'acc':>9}{'P':>9}{'R':>9}")
mt = {}
for tag, p in (("E0", pt_e0), ("E0 + 类先验校准", pt_cal)):
    m = full_metrics(yt.tolist(), p.tolist())
    mt[tag] = m
    print(f"  {tag:<18}{m['macro_f1']:>9.4f}{m['acc']:>9.4f}{m['precision']:>9.4f}"
          f"{m['recall']:>9.4f}")
r = mcnemar(list(zip(yt.tolist(), pt_cal.tolist())), list(zip(yt.tolist(), pt_e0.tolist())))
print(f"  McNemar p={r['p']:.4f} (+{r['cal_only']}/-{r['e0_only']})")
for lb in LABELS:
    a, b_ = mt["E0"]["per_class"][lb], mt["E0 + 类先验校准"]["per_class"][lb]
    print(f"    {lb:<9} F1 {a['f1']:.4f} -> {b_['f1']:.4f}  "
          f"(P {a['p']:.3f}->{b_['p']:.3f}, R {a['r']:.3f}->{b_['r']:.3f})")

print("\n  --- per condition (test) ---")
for cond in CONDS:
    idx = [i for i, r_ in enumerate(test_rows) if r_["condition"] == cond]
    g = yt[idx].tolist()
    a = full_metrics(g, pt_e0[idx].tolist())["macro_f1"]
    b_ = full_metrics(g, pt_cal[idx].tolist())["macro_f1"]
    print(f"  {cond:<11}{a:>9.4f}{b_:>9.4f}{b_ - a:>+9.4f}")

out = {"bias_full_pool": {"neg": float(b_full[0]), "neu": float(b_full[1]),
                          "pos": 0.0},
       "bias_per_fold": [{"bias": list(b), "in_fold_mf1": float(m)} for b, m in picks],
       "pool_nested": {"E0": m_e0, "calibrated": m_cal,
                       "mcnemar": mcnemar(
                           list(zip(y_pool[keep].tolist(), pred_cal[keep].tolist())),
                           list(zip(y_pool[keep].tolist(), pred_e0[keep].tolist())))},
       "test": {"E0": mt["E0"], "calibrated": mt["E0 + 类先验校准"],
                "mcnemar": mcnemar(list(zip(yt.tolist(), pt_cal.tolist())),
                                   list(zip(yt.tolist(), pt_e0.tolist())))}}
p = ROOT / "docs/results/class-prior-calibration.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
