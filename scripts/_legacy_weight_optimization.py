"""Optimise the legacy pipeline's fusion weight (head + old teacher).

Verified fact: the deployed `unguarded` score is exactly 0.5*head + 0.5*legacy, and
`light_mer_legacy_fusion.py` rejects any weight outside [0, 0.5]. So the pipeline has
never been allowed to trust the old teacher more than the small head, even though the
teacher is far stronger (MF1 .6146 vs .5189 on MER2023).

This script sweeps w in blend(w) = (1-w)*head + w*legacy over [0, 1], then selects w per
input condition by source-grouped nested CV, and finally re-fits the tiered neutral
protection on top of the tuned weight. Everything is scored out of fold on the 411 clips
x 4 conditions.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_legacy_weight_optimization.py
"""
import json, sys
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

from emotion_assistant.light_mer_legacy_fusion import LABELS, protect_neutral

CAPTURE = ROOT / ".runtime/uemo-d1/light-mer-stage2/mer2023-negative-guard/capture/guarded-baseline.jsonl"
CONDS = ("complete", "no_visual", "no_audio", "no_text")
IDX = {lb: i for i, lb in enumerate(LABELS)}
NEG, NEU, POS = 0, 1, 2
SEED = 20261211
OUTER, INNER = 5, 3
W_GRID = [round(x, 2) for x in np.arange(0.0, 1.001, 0.05)]
from math import comb as Ccomb


def load():
    rows = []
    with CAPTURE.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("condition") not in CONDS or r.get("truth") not in LABELS:
                continue
            if not all(isinstance(r.get(k), dict) and r[k].get("scores") for k in
                       ("light", "head", "legacy", "unguarded", "guarded")):
                continue
            rows.append(r)
    return rows


def vec(d):
    v = np.asarray([float(d["scores"][lb]) for lb in LABELS])
    s = v.sum()
    return v / s if s > 0 else np.asarray([1 / 3] * 3)


def metrics(gold, pred):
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
            "neg_r": rec[NEG], "neu_r": rec[NEU], "pos_r": rec[POS],
            "neu_p": prec[NEU], "pred_neu": pc[NEU]}


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "a_only": 0, "b_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(Ccomb(n, i) for i in range(k + 1)) / 2 ** n)),
            "a_only": b01, "b_only": b10}


rows = load()
for r in rows:
    for k in ("light", "head", "legacy", "unguarded", "guarded"):
        r["v_" + k] = vec(r[k])
    r["y"] = IDX[r["truth"]]
    r["votes"] = int(np.argmax(r["v_light"]) == NEU) + int(np.argmax(r["v_head"]) == NEU)
print(f"rows {len(rows)} | clips {len({r['source'] for r in rows})}")


def blend(r, w):
    v = (1 - w) * r["v_head"] + w * r["v_legacy"]
    return v / v.sum()


def blend_dict(r, w):
    v = blend(r, w)
    return {"status": "ok", "label": LABELS[int(np.argmax(v))],
            "scores": {lb: float(v[i]) for i, lb in enumerate(LABELS)}}


def tiered_strength(r, w, prm):
    t_lo, t_hi, w_mid = prm
    v = blend(r, w)
    gap = float(max(v[NEG], v[POS]) - v[NEU])
    if r["votes"] >= 2:
        return 0.5
    if r["votes"] == 1:
        return 0.0 if gap >= t_hi else (w_mid if gap >= t_lo else 0.5)
    return 0.5


def predict(sub, w, prm=None):
    out = []
    for r in sub:
        v = blend(r, w)
        if prm is not None:
            s = tiered_strength(r, w, prm)
            if s > 0:
                v = vec(protect_neutral(blend_dict(r, w), r["light"], r["head"], s))
        out.append(int(np.argmax(v)))
    return out


# ------------------------------------------------------------------ global curve
print("\n=== global weight curve (whole cohort, diagnostic only) ===")
print(f"  {'w':>5}{'acc':>9}{'MF1':>9}{'negR':>9}{'neuR':>9}{'posR':>9}")
print("  " + "-" * 50)
allY = [r["y"] for r in rows]
curve = {}
for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    m = metrics(allY, predict(rows, w))
    curve[w] = m
    print(f"  {w:>5.2f}{m['acc']:>9.4f}{m['macro_f1']:>9.4f}{m['neg_r']:>9.4f}"
          f"{m['neu_r']:>9.4f}{m['pos_r']:>9.4f}")
bestg = max(curve, key=lambda k: curve[k]["macro_f1"])
print(f"  best global w = {bestg} (MF1 {curve[bestg]['macro_f1']:.4f}, "
      f"vs deployed 0.5 -> {curve[0.5]['macro_f1']:.4f})")

# ------------------------------------------------------------------ nested per-condition w
def folds_of(rows_, k, seed):
    gs = sorted({r["source"] for r in rows_})
    order = np.random.default_rng(seed).permutation(len(gs))
    return {gs[i]: int(order[i]) % k for i in range(len(gs))}


def best_w(sub):
    y = [r["y"] for r in sub]
    best = (-1.0, None)
    for w in W_GRID:
        m = metrics(y, predict(sub, w))["macro_f1"]
        if m > best[0]:
            best = (m, w)
    return best


print("\n=== nested CV: weight selected per condition on inner folds only ===")
print(f"  {'cell':<11}{'n':>5}{'w=0.5':>9}{'tuned w':>9}{'Δ':>9}{'w picked':>10}")
print("  " + "-" * 56)
oof_w = {}
preds_tuned, preds_fixed, gold_oof, cells_oof = [], [], [], []
for cond in CONDS:
    sub = [r for r in rows if r["condition"] == cond]
    fold = folds_of(sub, OUTER, SEED)
    pick = [None] * len(sub)
    for f in range(OUTER):
        tr = [r for r in sub if fold[r["source"]] != f]
        idx_te = [i for i, r in enumerate(sub) if fold[r["source"]] == f]
        if not tr or not idx_te:
            continue
        _, w = best_w(tr)
        p = predict([sub[i] for i in idx_te], w)
        for i, v in zip(idx_te, p):
            pick[i] = w
    got = [i for i, w in enumerate(pick) if w is not None]
    y_g = [sub[i]["y"] for i in got]
    pt = [predict([sub[i]], pick[i])[0] for i in got]
    pf = predict([sub[i] for i in got], 0.5)
    mt, mf = metrics(y_g, pt), metrics(y_g, pf)
    oof_w[cond] = {"n": len(got), "tuned": mt, "fixed": mf, "w_hist": dict(Counter(pick[i] for i in got))}
    preds_tuned += pt
    preds_fixed += pf
    gold_oof += y_g
    cells_oof += [cond] * len(got)
    top = Counter(pick[i] for i in got).most_common(1)[0][0]
    print(f"  {cond:<11}{len(got):>5}{mf['macro_f1']:>9.4f}{mt['macro_f1']:>9.4f}"
          f"{mt['macro_f1']-mf['macro_f1']:>+9.4f}{top:>10.2f}")

print("\n=== pooled over four conditions (out of fold) ===")
print(f"  {'system':<26}{'acc':>9}{'MF1':>9}{'negR':>9}{'neuR':>9}{'posR':>9}")
print("  " + "-" * 72)
sysm = {}
for tag, p in (("部署 w=0.5 等权", preds_fixed), ("调优 w（逐条件）", preds_tuned)):
    m = metrics(gold_oof, p)
    sysm[tag] = (m, p)
    print(f"  {tag:<26}{m['acc']:>9.4f}{m['macro_f1']:>9.4f}{m['neg_r']:>9.4f}"
          f"{m['neu_r']:>9.4f}{m['pos_r']:>9.4f}")
r_ = mcnemar(list(zip(gold_oof, preds_tuned)), list(zip(gold_oof, preds_fixed)))
print(f"  McNemar tuned vs deployed: p={r_['p']:.4f} (+{r_['a_only']}/-{r_['b_only']})")

# ------------------------------------------------------------------ tune w + tiered protection
print("\n=== tune w together with tiered neutral protection ===")
T_LO = (0.05, 0.15, 0.30)
T_HI = (0.10, 0.20, 0.40, 0.60, 1.00)
W_MID = (0.0, 0.25, 0.375)
WC = [round(float(x), 1) for x in np.arange(0.2, 1.001, 0.1)]   # coarse w inside the joint search


def best_joint(sub):
    y = [r["y"] for r in sub]
    best = (-1.0, None, None)
    for w in WC:
        m = metrics(y, predict(sub, w))["macro_f1"]
        if m > best[0]:
            best = (m, w, None)
        for t_lo in T_LO:
            for t_hi in T_HI:
                if t_hi <= t_lo:
                    continue
                for w_mid in W_MID:
                    m2 = metrics(y, predict(sub, w, (t_lo, t_hi, w_mid)))["macro_f1"]
                    if m2 > best[0]:
                        best = (m2, w, (t_lo, t_hi, w_mid))
    return best


preds_joint, picks_joint = [], []
for cond in CONDS:
    sub = [r for r in rows if r["condition"] == cond]
    fold = folds_of(sub, OUTER, SEED)
    pick = [None] * len(sub)
    for f in range(OUTER):
        tr = [r for r in sub if fold[r["source"]] != f]
        idx_te = [i for i, r in enumerate(sub) if fold[r["source"]] == f]
        if not tr or not idx_te:
            continue
        _, w, prm = best_joint(tr)
        p = predict([sub[i] for i in idx_te], w, prm)
        for i, v in zip(idx_te, p):
            pick[i] = v
    got = [i for i, v in enumerate(pick) if v is not None]
    preds_joint += [pick[i] for i in got]
    picks_joint.append((cond, len(got)))

m_joint = metrics(gold_oof, preds_joint)
print(f"  {'调优 w + 分级保护':<26}{m_joint['acc']:>9.4f}{m_joint['macro_f1']:>9.4f}"
      f"{m_joint['neg_r']:>9.4f}{m_joint['neu_r']:>9.4f}{m_joint['pos_r']:>9.4f}")
for tag, p in (("调优 w + 分级 vs 部署", preds_fixed),
               ("调优 w + 分级 vs 仅调优 w", preds_tuned)):
    r_ = mcnemar(list(zip(gold_oof, preds_joint)), list(zip(gold_oof, p)))
    print(f"  McNemar {tag}: p={r_['p']:.4f} (+{r_['a_only']}/-{r_['b_only']})")

# ------------------------------------------------------------------ reference points
print("\n=== context (same cohort) ===")
for tag, fn in (("旧教师单独", lambda r: int(np.argmax(r["v_legacy"]))),
                ("head 单独", lambda r: int(np.argmax(r["v_head"]))),
                ("Light-MER 单独", lambda r: int(np.argmax(r["v_light"]))),
                ("完美定向（上界，用标签）",
                 lambda r: int(np.argmax(vec(protect_neutral(
                     {"status": "ok", "label": LABELS[int(np.argmax(r['v_unguarded']))],
                      "scores": {lb: float(r['v_unguarded'][i]) for i, lb in enumerate(LABELS)}},
                     r["light"], r["head"], 0.5))))
                 if r["y"] == NEU and r["votes"] >= 1 else int(np.argmax(r["v_unguarded"])))):
    p = [fn(r) for r in rows]
    m = metrics(allY, p)
    print(f"  {tag:<26} acc {m['acc']:.4f}  MF1 {m['macro_f1']:.4f}  "
          f"negR {m['neg_r']:.4f}  neuR {m['neu_r']:.4f}")

out = {"global_curve": {str(k): v for k, v in curve.items()},
       "best_global_w": bestg,
       "nested_per_condition": oof_w,
       "pooled": {"deployed_w05": sysm["部署 w=0.5 等权"][0],
                  "tuned_w": sysm["调优 w（逐条件）"][0],
                  "tuned_w_plus_tiered": m_joint,
                  "mcnemar_tuned_vs_deployed": mcnemar(
                      list(zip(gold_oof, preds_tuned)), list(zip(gold_oof, preds_fixed))),
                  "mcnemar_joint_vs_deployed": mcnemar(
                      list(zip(gold_oof, preds_joint)), list(zip(gold_oof, preds_fixed))),
                  "mcnemar_joint_vs_tuned": mcnemar(
                      list(zip(gold_oof, preds_joint)), list(zip(gold_oof, preds_tuned)))}}
p = ROOT / "docs/results/legacy-weight-optimization.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
