"""Tiered neutral protection on top of E0.

Mechanism (as specified):
  - both experts vote neutral          -> neutral score keeps weight 0.5 (full protection)
  - otherwise, look at the fused polarity gap g = max(P_neg, P_pos) - P_neu
        g >= t_hi  -> neutral weight drops to w_low   (protection fully lifted)
        g >= t_lo  -> neutral weight drops to w_mid   (partial)
        g <  t_lo  -> neutral weight stays 0.5        (evidence too weak to lift)

The point vs a flat bias: it only releases protection when the polarity evidence leads by
a stated margin, so a genuine neutral consensus is left alone.

Parameters are fitted per input condition by source-grouped nested CV on the 1,120-row
pool (outer 5 folds score, inner 3 folds choose). A flat (one-tier) variant is reported
alongside for contrast.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_neutral_protection_tiers.py
"""
import json, sys, itertools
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
NEG, NEU, POS = 0, 1, 2
UNIFORM = np.asarray([1 / 3] * 3)
SEED = 20261211
OUTER, INNER = 5, 3

W_GRID = (0.5, 0.375, 0.3, 0.25, 0.15, 0.0)
T_LO = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
T_HI = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
FIXED_GRID = W_GRID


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
        return {"p": 1.0, "new_only": 0, "old_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(Ccomb(n, i) for i in range(k + 1)) / 2 ** n)),
            "new_only": b01, "old_only": b10}


def fused(r):
    return 0.5 * r["plm"] + 0.5 * r["pq"]


def neut_votes(r):
    return int(np.argmax(r["plm"]) == NEU) + int(np.argmax(r["pq"]) == NEU)


def gap_of(p):
    return float(max(p[NEG], p[POS]) - p[NEU])


def apply_tiered(p, votes, prm):
    t_lo, t_hi, w_mid, w_low = prm
    if votes >= 2:
        w = 0.5
    else:
        g = gap_of(p)
        w = w_low if g >= t_hi else (w_mid if g >= t_lo else 0.5)
    q = p.copy()
    q[NEU] = p[NEU] * w / 0.5          # weight relative to the 0.5 baseline
    s = q.sum()
    return q / s if s > 0 else p


def predict(rows, prm, tiered=True, fixed_w=None):
    out = []
    for r in rows:
        p = fused(r)
        if tiered:
            q = apply_tiered(p, neut_votes(r), prm)
        else:
            w = fixed_w
            qq = p.copy()
            qq[NEU] = p[NEU] * w / 0.5
            s = qq.sum()
            q = qq / s if s > 0 else p
        out.append(int(np.argmax(q)))
    return np.asarray(out)


def folds_of(rows, k, seed):
    gs = sorted({(r["dataset"], r["source"]) for r in rows})
    order = np.random.default_rng(seed).permutation(len(gs))
    return {gs[i]: int(order[i]) % k for i in range(len(gs))}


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
print(f"pool {len(pool)} | test {len(test_rows)}")

# how often does the mechanism even engage?
for tag, rows in (("pool", pool), ("test", test_rows)):
    v = Counter(neut_votes(r) for r in rows)
    print(f"  {tag} neutral-vote counts: 0={v[0]} 1={v[1]} 2={v[2]}")


def select_per_condition(rows, tiered=True):
    """Choose parameters per condition by maximising macro-F1 on these rows."""
    out = {}
    for cond in CONDS:
        sub = [r for r in rows if r["condition"] == cond]
        if not sub:
            continue
        y = [IDX[r["truth"]] for r in sub]
        best = (-1.0, None)
        if tiered:
            for t_lo, t_hi, w_mid, w_low in itertools.product(T_LO, T_HI, W_GRID, W_GRID):
                if t_hi <= t_lo or w_low > w_mid:
                    continue
                p = predict(sub, (t_lo, t_hi, w_mid, w_low))
                m = full_metrics(y, p.tolist())["macro_f1"]
                if m > best[0]:
                    best = (m, (t_lo, t_hi, w_mid, w_low))
        else:
            for w in FIXED_GRID:
                p = predict(sub, None, tiered=False, fixed_w=w)
                m = full_metrics(y, p.tolist())["macro_f1"]
                if m > best[0]:
                    best = (m, w)
        out[cond] = best
    return out


# ------------------------------------------------------------------ nested on pool
print("\n=== pool: nested source-grouped CV ===")
fold = folds_of(pool, OUTER, SEED)
fid = np.array([fold[(r["dataset"], r["source"])] for r in pool])
y_pool = np.asarray([IDX[r["truth"]] for r in pool])

for label, tiered in (("分级中性保护", True), ("固定中性保护（对照）", False)):
    pred = np.full(len(pool), -1)
    picks = []
    for f in range(OUTER):
        te, tr = fid == f, fid != f
        if tr.sum() < 20 or te.sum() == 0:
            continue
        sel = select_per_condition([r for i, r in enumerate(pool) if tr[i]], tiered)
        picks.append(sel)
        for cond in CONDS:
            rows_te = [pool[i] for i in np.where(te)[0]
                       if pool[i]["condition"] == cond]
            idx_te = [i for i in np.where(te)[0] if pool[i]["condition"] == cond]
            if not rows_te:
                continue
            prm = sel[cond][1]
            p = predict(rows_te, prm, tiered=tiered, fixed_w=prm if not tiered else None)
            for i, v in zip(idx_te, p):
                pred[i] = v
    keep = pred >= 0
    m = full_metrics(y_pool[keep].tolist(), pred[keep].tolist())
    rows_keep = [r for i, r in enumerate(pool) if keep[i]]
    p0 = predict(rows_keep, None, tiered=False, fixed_w=0.5)
    m0 = full_metrics(y_pool[keep].tolist(), p0.tolist())
    print(f"\n  {label}")
    print(f"    E0               MF1 {m0['macro_f1']:.4f}  acc {m0['acc']:.4f}")
    print(f"    {label:<16} MF1 {m['macro_f1']:.4f}  acc {m['acc']:.4f}  "
          f"Δ {m['macro_f1']-m0['macro_f1']:+.4f}")
    r_ = mcnemar(list(zip(y_pool[keep].tolist(), pred[keep].tolist())),
                 list(zip(y_pool[keep].tolist(), p0.tolist())))
    print(f"    McNemar p={r_['p']:.4f} (+{r_['new_only']}/-{r_['old_only']})")
    if picks:
        print("    per-fold parameters: " + " | ".join(
            ", ".join(f"{c}:{tuple(v[1]) if isinstance(v[1], tuple) else v[1]}"
                      for c, v in sel.items()) for sel in picks[:2]) + " ...")

# ------------------------------------------------------------------ fit full pool -> test
print("\n=== fit on whole pool, evaluate on the 400-row test set ===")
sel_t = select_per_condition(pool, tiered=True)
sel_f = select_per_condition(pool, tiered=False)
print("  tiered parameters chosen on pool: " +
      ", ".join(f"{c}: tlo={v[1][0]} thi={v[1][1]} wmid={v[1][2]} wlow={v[1][3]}"
                for c, v in sel_t.items()))
print("  flat weights chosen on pool:      " +
      ", ".join(f"{c}: w={v[1]}" for c, v in sel_f.items()))

y_test = np.asarray([IDX[r["truth"]] for r in test_rows])
p_e0 = predict(test_rows, None, tiered=False, fixed_w=0.5)
# preserve original row order
p_tier = np.empty(len(test_rows), dtype=int)
p_flat = np.empty(len(test_rows), dtype=int)
for c in CONDS:
    M = np.asarray([i for i, r in enumerate(test_rows) if r["condition"] == c])
    if M.size == 0:
        continue
    sub = [test_rows[i] for i in M]
    p_tier[M] = predict(sub, sel_t[c][1], tiered=True)
    p_flat[M] = predict(sub, None, tiered=False, fixed_w=sel_f[c][1])

print(f"\n  {'system':<26}{'MF1':>9}{'acc':>9}{'P':>9}{'R':>9}")
print("  " + "-" * 62)
for tag, p in (("E0", p_e0), ("固定中性保护", p_flat), ("分级中性保护", p_tier)):
    m = full_metrics(y_test.tolist(), p.tolist())
    print(f"  {tag:<26}{m['macro_f1']:>9.4f}{m['acc']:>9.4f}{m['precision']:>9.4f}"
          f"{m['recall']:>9.4f}")
for tag, p in (("固定 vs E0", p_flat), ("分级 vs E0", p_tier)):
    r_ = mcnemar(list(zip(y_test.tolist(), p.tolist())),
                 list(zip(y_test.tolist(), p_e0.tolist())))
    print(f"  McNemar {tag}: p={r_['p']:.4f} (+{r_['new_only']}/-{r_['old_only']})")

print("\n  --- neutral class on test ---")
for tag, p in (("E0", p_e0), ("固定", p_flat), ("分级", p_tier)):
    m = full_metrics(y_test.tolist(), p.tolist())
    c = m["per_class"]["neutral"]
    print(f"    {tag:<6} neutral P {c['p']:.4f}  R {c['r']:.4f}  F1 {c['f1']:.4f}")

print("\n  --- per condition (test, MF1) ---")
print(f"    {'cell':<11}{'E0':>9}{'固定':>9}{'分级':>9}")
for c_ in CONDS:
    M = [i for i, r in enumerate(test_rows) if r["condition"] == c_]
    g = [y_test[i] for i in M]
    a = full_metrics(g, [int(p_e0[i]) for i in M])["macro_f1"]
    b = full_metrics(g, [int(p_flat[i]) for i in M])["macro_f1"]
    d = full_metrics(g, [int(p_tier[i]) for i in M])["macro_f1"]
    print(f"    {c_:<11}{a:>9.4f}{b:>9.4f}{d:>9.4f}")

out = {
    "pool_tiered_params": {c: list(v[1]) for c, v in sel_t.items()},
    "pool_flat_params": {c: v[1] for c, v in sel_f.items()},
    "test": {
        "E0": full_metrics(y_test.tolist(), p_e0.tolist()),
        "flat": full_metrics(y_test.tolist(), p_flat.tolist()),
        "tiered": full_metrics(y_test.tolist(), p_tier.tolist()),
    },
    "test_mcnemar": {
        "flat_vs_E0": mcnemar(list(zip(y_test.tolist(), p_flat.tolist())),
                              list(zip(y_test.tolist(), p_e0.tolist()))),
        "tiered_vs_E0": mcnemar(list(zip(y_test.tolist(), p_tier.tolist())),
                                list(zip(y_test.tolist(), p_e0.tolist()))),
    },
}
p = ROOT / "docs/results/neutral-protection-tiers.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
