"""Per-condition metric table: E0 vs Light-MER alone (the deployed head), on the
400-row expanded test set (100 clips x 4 conditions).

Everything else in docs/results is aggregated over conditions; the deployment question
("what happens when audio / text / video is missing?") needs the four cells separately.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_compare_per_condition.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
from math import comb as C

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

from emotion_assistant.light_mer_head import LABELS, predict_head

IDX = {lb: i for i, lb in enumerate(LABELS)}
CONDS = ("complete", "no_audio", "no_text", "no_visual")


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
    tp, pred_c, gold_c = Counter(), Counter(pred), Counter(gold)
    for g, p in zip(gold, pred):
        if g == p:
            tp[g] += 1
    prec = [tp[i] / pred_c[i] if pred_c[i] else 0.0 for i in range(3)]
    rec = [tp[i] / gold_c[i] if gold_c[i] else 0.0 for i in range(3)]
    f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0
          for i in range(3)]
    return {"n": n, "acc": sum(tp.values()) / n,
            "precision": sum(prec) / 3, "recall": sum(rec) / 3,
            "macro_f1": sum(f1) / 3,
            "per_class": {LABELS[i]: {"p": prec[i], "r": rec[i], "f1": f1[i]}
                          for i in range(3)}}


def label_of(s):
    return IDX[max(s, key=s.get)]


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "e0_only": 0, "lm_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(C(n, i) for i in range(k + 1)) / 2 ** n)),
            "e0_only": b01, "lm_only": b10}


head = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
rows = load_rows("test-expanded-features-full.jsonl")
print(f"rows: {len(rows)}")

UNIFORM = {lb: 1 / 3 for lb in LABELS}


def lm_of(r):
    return predict_head(r["features"], head).get("scores") or UNIFORM


def e0_of(r):
    p, q = lm_of(r), r["pq"] or UNIFORM
    return {lb: 0.5 * p[lb] + 0.5 * q[lb] for lb in LABELS}


out = {"overall": {}, "cells": {}, "mcnemar": {}}
for cond in CONDS:
    sub = [r for r in rows if r["condition"] == cond]
    gold = [IDX[r["truth"]] for r in sub]
    pl = [label_of(lm_of(r)) for r in sub]
    pe = [label_of(e0_of(r)) for r in sub]
    pq = [label_of(r["pq"] or UNIFORM) for r in sub]
    ml, me, mq = full_metrics(gold, pl), full_metrics(gold, pe), full_metrics(gold, pq)
    out["cells"][cond] = {"lm": ml, "qwen": mq, "e0": me}
    out["mcnemar"][cond] = mcnemar(list(zip(gold, pe)), list(zip(gold, pl)))
    print(f"\n=== {cond}  (n={ml['n']}) ===")
    print(f"  {'':<14}{'acc':>8}{'P':>8}{'R':>8}{'F1':>8}")
    for tag, m in (("Light-MER", ml), ("Qwen", mq), ("E0", me)):
        print(f"  {tag:<14}{m['acc']:>8.4f}{m['precision']:>8.4f}"
              f"{m['recall']:>8.4f}{m['macro_f1']:>8.4f}")
    print(f"  {'E0 - LM':<14}{me['acc']-ml['acc']:>+8.4f}"
          f"{me['precision']-ml['precision']:>+8.4f}"
          f"{me['recall']-ml['recall']:>+8.4f}"
          f"{me['macro_f1']-ml['macro_f1']:>+8.4f}")
    r = out["mcnemar"][cond]
    print(f"  McNemar E0 vs LM: p={r['p']:.4f} (E0-only {r['e0_only']}, LM-only {r['lm_only']})")

# aggregate over all 400 rows
gold = [IDX[r["truth"]] for r in rows]
pl = [label_of(lm_of(r)) for r in rows]
pe = [label_of(e0_of(r)) for r in rows]
ml, me = full_metrics(gold, pl), full_metrics(gold, pe)
out["overall"] = {"lm": ml, "e0": me, "mcnemar": mcnemar(list(zip(gold, pe)), list(zip(gold, pl)))}
print(f"\n=== all 400 rows ===")
print(f"  {'':<14}{'acc':>8}{'P':>8}{'R':>8}{'F1':>8}")
for tag, m in (("Light-MER", ml), ("E0", me)):
    print(f"  {tag:<14}{m['acc']:>8.4f}{m['precision']:>8.4f}"
          f"{m['recall']:>8.4f}{m['macro_f1']:>8.4f}")
print(f"  {'E0 - LM':<14}{me['acc']-ml['acc']:>+8.4f}"
      f"{me['precision']-ml['precision']:>+8.4f}{me['recall']-ml['recall']:>+8.4f}"
      f"{me['macro_f1']-ml['macro_f1']:>+8.4f}")
r = out["overall"]["mcnemar"]
print(f"  McNemar p={r['p']:.4f} (E0-only {r['e0_only']}, LM-only {r['lm_only']})")

p = ROOT / "docs/results/per-condition-vs-lm.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {p}")
