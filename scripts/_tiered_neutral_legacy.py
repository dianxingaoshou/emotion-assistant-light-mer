"""Tiered neutral protection on the legacy pipeline (Light-MER + old teacher + fixed guard).

The deployed default is "Light-MER + 旧教师 + 固定中性保护": equal-weight fusion, then
`protect_neutral(blended, light, head, 0.5)` which raises neutral support toward whichever
component already predicts neutral. On MER2023 / no_text that guard moves 124 polarity
cases to neutral: it recovers 16 true neutrals but breaks 90 correct polarity calls
(75 negative, 15 positive) - accuracy .7567 -> .5766.

This script replaces the flat strength with a three-tier rule and asks whether it keeps
the 16 recovered neutrals while giving back the 90 broken ones:

    votes = how many of (light, head) predict neutral
    gap   = max(P_neg, P_pos) - P_neu on the unguarded fusion
    votes == 2            -> strength 0.5        (consensus keeps full protection)
    votes == 1, gap >= hi -> strength 0.0        (polarity leads by enough: exempt)
    votes == 1, gap >= lo -> strength w_mid      (0.25 or 0.375)
    otherwise             -> strength 0.5

Parameters are chosen per input condition by source-grouped CV over the 411 MER2023 clips.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_tiered_neutral_legacy.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
from math import comb as Ccomb

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / ".runtime/publish/qwen-review-guard-release"
sys.path.insert(0, str(RELEASE))

from emotion_assistant.light_mer_legacy_fusion import LABELS, protect_neutral

CAPTURE = ROOT / ".runtime/uemo-d1/light-mer-stage2/mer2023-negative-guard/capture/guarded-baseline.jsonl"
CONDS = ("complete", "no_visual", "no_audio", "no_text")
IDX = {lb: i for i, lb in enumerate(LABELS)}
NEG, NEU, POS = 0, 1, 2
SEED = 20261211
K = 5

T_LO = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
T_HI = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80)
W_MID = (0.0, 0.25, 0.375, 0.5)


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
    sc = d["scores"]
    v = np.asarray([float(sc[lb]) for lb in LABELS])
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
            "neu_p": prec[NEU], "neu_f1": f1[NEU], "pred_neu": pc[NEU]}


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "a_only": 0, "b_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(Ccomb(n, i) for i in range(k + 1)) / 2 ** n)),
            "a_only": b01, "b_only": b10}


# ------------------------------------------------------------------ data
rows = load()
print(f"rows: {len(rows)}  conditions: {dict(Counter(r['condition'] for r in rows))}")
print(f"truth: {dict(Counter(r['truth'] for r in rows))}")
for r in rows:
    r["v_light"] = vec(r["light"])
    r["v_head"] = vec(r["head"])
    r["v_legacy"] = vec(r["legacy"])
    r["v_unguarded"] = vec(r["unguarded"])
    r["v_guarded"] = vec(r["guarded"])
    r["votes"] = int(np.argmax(r["v_light"]) == NEU) + int(np.argmax(r["v_head"]) == NEU)
    r["gap"] = float(max(r["v_unguarded"][NEG], r["v_unguarded"][POS])
                     - r["v_unguarded"][NEU])

# ------------------------------------------------------------------ fidelity check
print("\n=== fidelity: reproduce the deployed fixed guard from light+head+unguarded ===")
agree = 0
for r in rows:
    out = protect_neutral(r["unguarded"], r["light"], r["head"], 0.5)
    got = vec(out)
    if int(np.argmax(got)) == int(np.argmax(r["v_guarded"])):
        agree += 1
print(f"  label match: {agree}/{len(rows)} ({agree/len(rows):.3%})")

# ------------------------------------------------------------------ baselines
print("\n=== baselines on MER2023 (411 clips x 4 conditions) ===")
print(f"  {'system':<26}{'acc':>8}{'MF1':>8}{'negR':>8}{'neuR':>8}{'posR':>8}{'predNeu':>9}")
print("  " + "-" * 74)
BASE = {}
for tag, key in (("Light-MER", "v_light"), ("小分类头 head", "v_head"),
                 ("旧教师 legacy", "v_legacy"), ("等权融合 unguarded", "v_unguarded"),
                 ("固定保护 guarded", "v_guarded")):
    pred = [int(np.argmax(r[key])) for r in rows]
    BASE[tag] = pred
    m = metrics([IDX[r["truth"]] for r in rows], pred)
    print(f"  {tag:<26}{m['acc']:>8.4f}{m['macro_f1']:>8.4f}{m['neg_r']:>8.4f}"
          f"{m['neu_r']:>8.4f}{m['pos_r']:>8.4f}{m['pred_neu']:>9}")

# ------------------------------------------------------------------ tiered rule
def tiered(r, prm):
    t_lo, t_hi, w_mid = prm
    if r["votes"] >= 2:
        strength = 0.5
    elif r["votes"] == 1:
        strength = 0.0 if r["gap"] >= t_hi else (w_mid if r["gap"] >= t_lo else 0.5)
    else:
        strength = 0.5
    if strength == 0.0:
        return r["v_unguarded"]
    return vec(protect_neutral(r["unguarded"], r["light"], r["head"], strength))


def predict(sub, prm):
    return [int(np.argmax(tiered(r, prm))) for r in sub]


def best_params(sub):
    y = [IDX[r["truth"]] for r in sub]
    best = (-1.0, None)
    for t_lo in T_LO:
        for t_hi in T_HI:
            if t_hi <= t_lo:
                continue
            for w_mid in W_MID:
                m = metrics(y, predict(sub, (t_lo, t_hi, w_mid)))["macro_f1"]
                if m > best[0]:
                    best = (m, (t_lo, t_hi, w_mid))
    return best


def folds(rows_, k, seed):
    gs = sorted({r["source"] for r in rows_})
    order = np.random.default_rng(seed).permutation(len(gs))
    return {gs[i]: int(order[i]) % k for i in range(len(gs))}


print("\n=== tiered protection, source-grouped CV, per condition ===")
print(f"  {'cell':<11}{'n':>5}{'unguard':>9}{'fixed':>9}{'tiered':>9}{'Δ vs fixed':>12}"
      f"{'params (lo/hi/wmid)':>24}")
print("  " + "-" * 82)
oof = {}
oof_pred = {}
params = {}
for cond in CONDS:
    sub = [r for r in rows if r["condition"] == cond]
    y = [IDX[r["truth"]] for r in sub]
    fold = folds(sub, K, SEED)
    pred = [None] * len(sub)
    picks = []
    for f in range(K):
        tr = [r for r in sub if fold[r["source"]] != f]
        te_idx = [i for i, r in enumerate(sub) if fold[r["source"]] == f]
        if not tr or not te_idx:
            continue
        m, prm = best_params(tr)
        picks.append((prm, m))
        for i, p in zip(te_idx, predict([sub[i] for i in te_idx], prm)):
            pred[i] = p
    got = [i for i, p in enumerate(pred) if p is not None]
    y_g = [y[i] for i in got]
    tier = [pred[i] for i in got]
    fixed = [int(np.argmax(sub[i]["v_guarded"])) for i in got]
    ung = [int(np.argmax(sub[i]["v_unguarded"])) for i in got]
    ma, mf, mt = metrics(y_g, ung), metrics(y_g, fixed), metrics(y_g, tier)
    oof[cond] = {"n": len(got), "unguarded": ma, "fixed": mf, "tiered": mt,
                 "mcnemar_vs_fixed": mcnemar(list(zip(y_g, tier)), list(zip(y_g, fixed))),
                 "mcnemar_vs_unguarded": mcnemar(list(zip(y_g, tier)), list(zip(y_g, ung)))}
    oof_pred[cond] = {"y": y_g, "tiered": tier, "fixed": fixed, "unguarded": ung,
                      "rows": [sub[i] for i in got]}
    top = Counter(p for p, _ in picks).most_common(1)[0][0]
    params[cond] = top
    print(f"  {cond:<11}{len(got):>5}{ma['macro_f1']:>9.4f}{mf['macro_f1']:>9.4f}"
          f"{mt['macro_f1']:>9.4f}{mt['macro_f1']-mf['macro_f1']:>+12.4f}"
          f"{str(top):>24}")
    print(f"  {'':<11}{'acc':>5}{ma['acc']:>9.4f}{mf['acc']:>9.4f}{mt['acc']:>9.4f}"
          f"{'neuR':>8}{mt['neu_r']:>8.4f} (fixed {mf['neu_r']:.4f})")

# ------------------------------------------------------------------ pooled
allY = sum((v["y"] for v in oof_pred.values()), [])
allT = sum((v["tiered"] for v in oof_pred.values()), [])
allF = sum((v["fixed"] for v in oof_pred.values()), [])
allU = sum((v["unguarded"] for v in oof_pred.values()), [])
print("\n=== pooled over all four conditions ===")
print(f"  {'system':<22}{'acc':>8}{'MF1':>8}{'negR':>8}{'neuR':>8}{'posR':>8}")
print("  " + "-" * 62)
for tag, p in (("等权融合 unguarded", allU), ("固定保护（现方案）", allF),
               ("分级保护（新方案）", allT)):
    m = metrics(allY, p)
    print(f"  {tag:<22}{m['acc']:>8.4f}{m['macro_f1']:>8.4f}{m['neg_r']:>8.4f}"
          f"{m['neu_r']:>8.4f}{m['pos_r']:>8.4f}")
for tag, p in (("分级 vs 固定", allF), ("分级 vs 等权", allU)):
    r_ = mcnemar(list(zip(allY, allT)), list(zip(allY, p)))
    print(f"  McNemar {tag}: p={r_['p']:.4f} (+{r_['a_only']}/-{r_['b_only']})")

# ------------------------------------------------------------------ what the tiers did
print("\n=== effect decomposition (all conditions, OOF) ===")
tot = len(allY)
for lab, val in (("固定把正确极性改成中性", None),):
    pass
fix_broke = sum(1 for y, f, u in zip(allY, allF, allU) if u == y and f == NEU and y != NEU)
tier_broke = sum(1 for y, f, u in zip(allY, allT, allU) if u == y and f == NEU and y != NEU)
fix_saved = sum(1 for y, f, u in zip(allY, allF, allU) if u != y and f == y)
tier_saved = sum(1 for y, f, u in zip(allY, allT, allU) if u != y and f == y)
print(f"  固定保护: 改坏正确极性 {fix_broke}, 救回错判 {fix_saved}, 净 {fix_saved-fix_broke:+d}")
print(f"  分级保护: 改坏正确极性 {tier_broke}, 救回错判 {tier_saved}, 净 {tier_saved-tier_broke:+d}")

# ------------------------------------------------------------------ oracle ceiling
print("\n=== ceiling: protect only the true neutrals, never touch polarity ===")
oracle, oracle_y = [], []
for v in oof_pred.values():
    for r, y, p in zip(v["rows"], v["y"], v["unguarded"]):
        oracle_y.append(y)
        if r["truth"] == "neutral" and r["votes"] >= 1:
            oracle.append(int(np.argmax(vec(protect_neutral(
                r["unguarded"], r["light"], r["head"], 0.5)))))
        else:
            oracle.append(p)
m = metrics(oracle_y, oracle)
print(f"  acc {m['acc']:.4f}  MF1 {m['macro_f1']:.4f}  neuR {m['neu_r']:.4f} "
      f"(fixed acc {metrics(allY, allF)['acc']:.4f})")

out = {"params": {k: list(v) for k, v in params.items()}, "per_condition": oof,
       "pooled": {"unguarded": metrics(allY, allU), "fixed": metrics(allY, allF),
                  "tiered": metrics(allY, allT),
                  "mcnemar_tiered_vs_fixed": mcnemar(list(zip(allY, allT)),
                                                     list(zip(allY, allF))),
                  "mcnemar_tiered_vs_unguarded": mcnemar(list(zip(allY, allT)),
                                                         list(zip(allY, allU)))},
       "effect": {"fixed_broke": fix_broke, "fixed_saved": fix_saved,
                  "tiered_broke": tier_broke, "tiered_saved": tier_saved}}
p = ROOT / "docs/results/tiered-neutral-legacy.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
