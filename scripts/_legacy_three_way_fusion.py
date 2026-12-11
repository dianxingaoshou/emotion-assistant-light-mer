"""Three-way fusion for the legacy pipeline: head + old teacher + Light-MER.

Verified fact: the deployed blend is exactly 0.5*head + 0.5*legacy - Light-MER is
computed but never fused. That matters because the pipeline's bottleneck is neutral
detection, and on MER2023 the three components have very different neutral recall:

    Light-MER   neuR .6562  (highest)   MF1 .4791
    head        neuR .4938              MF1 .5189
    old teacher neuR .2188  (lowest)    MF1 .6146

A small Light-MER weight may therefore buy neutral recall at a much lower accuracy cost
than a hard neutral guard (which drops accuracy .7537 -> .5835). Weights live on the
simplex and are selected per input condition by source-grouped nested CV.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_legacy_three_way_fusion.py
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
OUTER = 5
STEP = 0.05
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


rows = load()
for r in rows:
    for k in ("light", "head", "legacy", "unguarded", "guarded"):
        r["v_" + k] = vec(r[k])
    r["y"] = IDX[r["truth"]]
    r["votes"] = int(np.argmax(r["v_light"]) == NEU) + int(np.argmax(r["v_head"]) == NEU)
print(f"rows {len(rows)} | clips {len({r['source'] for r in rows})}")

# simplex grid: (w_light, w_head, w_legacy)
tri = []
n = int(round(1 / STEP))
for i in range(n + 1):
    for j in range(n + 1 - i):
        k = n - i - j
        tri.append((round(i * STEP, 3), round(j * STEP, 3), round(k * STEP, 3)))
print(f"simplex grid: {len(tri)} points (step {STEP})")

# precompute blended vectors per row per weight (cheap: 3 x 66 per row)
CACHE = {}
KEY = {"light": "v_light", "head": "v_head", "legacy": "v_legacy"}
for r in rows:
    for w in tri:
        v = w[0] * r["v_light"] + w[1] * r["v_head"] + w[2] * r["v_legacy"]
        CACHE[(r["source"], r["condition"], w)] = v / v.sum()


def pred(sub, w):
    return [int(np.argmax(CACHE[(r["source"], r["condition"], w)])) for r in sub]


def best_w(sub):
    y = [r["y"] for r in sub]
    best = (-1.0, None)
    for w in tri:
        m = metrics(y, pred(sub, w))["macro_f1"]
        if m > best[0]:
            best = (m, w)
    return best


def folds_of(rows_, k, seed):
    gs = sorted({r["source"] for r in rows_})
    order = np.random.default_rng(seed).permutation(len(gs))
    return {gs[i]: int(order[i]) % k for i in range(len(gs))}


# ------------------------------------------------------------------ nested
print("\n=== nested CV: three-way weights per condition ===")
print(f"  {'cell':<11}{'n':>5}{'2way .50/.50':>14}{'3way tuned':>12}{'Δ':>9}"
      f"   weights (L/H/T)")
print("  " + "-" * 86)
preds3, preds2, gold, hist = [], [], [], {}
for cond in CONDS:
    sub = [r for r in rows if r["condition"] == cond]
    fold = folds_of(sub, OUTER, SEED)
    pick = [None] * len(sub)
    for f in range(OUTER):
        tr = [r for r in sub if fold[r["source"]] != f]
        idx = [i for i, r in enumerate(sub) if fold[r["source"]] == f]
        if not tr or not idx:
            continue
        _, w = best_w(tr)
        for i, v in zip(idx, pred([sub[i] for i in idx], w)):
            pick[i] = v
    got = [i for i, v in enumerate(pick) if v is not None]
    y_g = [sub[i]["y"] for i in got]
    p3 = [pick[i] for i in got]
    p2 = [int(np.argmax(sub[i]["v_unguarded"])) for i in got]
    m3, m2 = metrics(y_g, p3), metrics(y_g, p2)
    preds3 += p3
    preds2 += p2
    gold += y_g
    # what weight did the folds settle on? report the modal per-condition pick
    print(f"  {cond:<11}{len(got):>5}{m2['macro_f1']:>14.4f}{m3['macro_f1']:>12.4f}"
          f"{m3['macro_f1']-m2['macro_f1']:>+9.4f}")
    hist[cond] = {"n": len(got), "two_way": m2, "three_way": m3}

print("\n=== weights selected on the full data per condition (for inspection only) ===")
for cond in CONDS:
    sub = [r for r in rows if r["condition"] == cond]
    m, w = best_w(sub)
    print(f"  {cond:<11} light={w[0]:.2f} head={w[1]:.2f} legacy={w[2]:.2f}  "
          f"in-sample MF1 {m:.4f}")

print("\n=== pooled over four conditions (out of fold) ===")
print(f"  {'system':<28}{'acc':>9}{'MF1':>9}{'negR':>9}{'neuR':>9}{'posR':>9}")
print("  " + "-" * 74)
res = {}
for tag, p in (("部署 2way .50/.50", preds2), ("3way 调优", preds3)):
    m = metrics(gold, p)
    res[tag] = (m, p)
    print(f"  {tag:<28}{m['acc']:>9.4f}{m['macro_f1']:>9.4f}{m['neg_r']:>9.4f}"
          f"{m['neu_r']:>9.4f}{m['pos_r']:>9.4f}")

# fixed guard / tiered for context
fy = [r["y"] for r in rows]
for tag, p in (("固定保护 fixed", [int(np.argmax(r["v_guarded"])) for r in rows]),
               ("完美定向（上界）",
                [int(np.argmax(vec(protect_neutral(r["unguarded"], r["light"], r["head"], 0.5))))
                 if r["y"] == NEU and r["votes"] >= 1 else int(np.argmax(r["v_unguarded"]))
                 for r in rows])):
    m = metrics(fy, p)
    print(f"  {tag:<28}{m['acc']:>9.4f}{m['macro_f1']:>9.4f}{m['neg_r']:>9.4f}"
          f"{m['neu_r']:>9.4f}{m['pos_r']:>9.4f}")

r_ = mcnemar(list(zip(gold, preds3)), list(zip(gold, preds2)))
print(f"\n  McNemar 3way vs 2way: p={r_['p']:.4f} (+{r_['a_only']}/-{r_['b_only']})")

out = {"per_condition": hist,
       "pooled": {"two_way": res["部署 2way .50/.50"][0],
                  "three_way": res["3way 调优"][0],
                  "mcnemar": mcnemar(list(zip(gold, preds3)), list(zip(gold, preds2)))},
       "full_data_picks": {c: best_w([r for r in rows if r["condition"] == c])[1]
                           for c in CONDS}}
p = ROOT / "docs/results/legacy-three-way-fusion.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
