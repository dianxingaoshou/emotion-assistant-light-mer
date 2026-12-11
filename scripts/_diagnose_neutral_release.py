"""Diagnostic (NOT a selection procedure): does releasing neutral protection on
single-vote rows help at all, under E0?

The pool chose w=0.5 (do nothing) for both the tiered and the flat variant, which means
"replace the flat protection with a tiered one" has no target here: E0 never applied an
explicit neutral boost. Its neutral over-prediction comes from the arithmetic mean being
mode-seeking, so the question becomes whether *any* neutral down-weight on single-vote
rows recovers precision.

This sweeps w on the test set and reports it as a diagnostic curve only. Nothing here is
selected; the point is to see whether a direction exists before spending effort on it.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_diagnose_neutral_release.py
"""
import json, sys
from pathlib import Path
from collections import Counter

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


def m(gold, pred):
    n = len(gold)
    tp, pc, gc = Counter(), Counter(pred), Counter(gold)
    for g, p in zip(gold, pred):
        if g == p:
            tp[g] += 1
    prec = [tp[i] / pc[i] if pc[i] else 0.0 for i in range(3)]
    rec = [tp[i] / gc[i] if gc[i] else 0.0 for i in range(3)]
    f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0
          for i in range(3)]
    return {"acc": sum(tp.values()) / n, "precision": sum(prec) / 3,
            "recall": sum(rec) / 3, "macro_f1": sum(f1) / 3,
            "neu_p": prec[NEU], "neu_r": rec[NEU], "neu_f1": f1[NEU],
            "pred_neu": pc[NEU]}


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


def votes(r):
    return int(np.argmax(r["plm"]) == NEU) + int(np.argmax(r["pq"]) == NEU)


def sweep(rows, tag):
    """Reduce neutral weight ONLY on rows with exactly one neutral vote."""
    y = [IDX[r["truth"]] for r in rows]
    print(f"\n=== {tag} (n={len(rows)}) — neutral weight released on single-vote rows ===")
    print(f"  {'w_neu':>7}{'MF1':>9}{'acc':>9}{'P':>9}{'R':>9}{'neuF1':>9}{'neuP':>8}"
          f"{'neuR':>8}{'predNeu':>9}")
    print("  " + "-" * 76)
    for w in (0.5, 0.45, 0.375, 0.3, 0.25, 0.15, 0.0):
        pred = []
        for r in rows:
            p = (0.5 * r["plm"] + 0.5 * r["pq"]).copy()
            if votes(r) == 1:
                p[NEU] *= w / 0.5
                s = p.sum()
                p = p / s if s > 0 else p
            pred.append(int(np.argmax(p)))
        r_ = m(y, pred)
        print(f"  {w:>7.3f}{r_['macro_f1']:>9.4f}{r_['acc']:>9.4f}{r_['precision']:>9.4f}"
              f"{r_['recall']:>9.4f}{r_['neu_f1']:>9.4f}{r_['neu_p']:>8.4f}"
              f"{r_['neu_r']:>8.4f}{r_['pred_neu']:>9}")
    return y


sweep(pool, "pool, out-of-fold (balanced 33/33/33)")
sweep(test_rows, "test (natural 46/32/22)")

print("\n=== how many single-vote rows are actually wrong about neutral? ===")
for tag, rows in (("pool", pool), ("test", test_rows)):
    sv = [r for r in rows if votes(r) == 1]
    both = [r for r in rows if votes(r) == 2]
    def stat(sub):
        truth_neu = sum(1 for r in sub if r["truth"] == "neutral")
        pred_neu = sum(1 for r in sub if int(np.argmax(
            0.5 * r["plm"] + 0.5 * r["pq"])) == NEU)
        correct = sum(1 for r in sub if r["truth"] == "neutral"
                      and int(np.argmax(0.5 * r["plm"] + 0.5 * r["pq"])) == NEU)
        return len(sub), truth_neu, pred_neu, correct
    for name, sub in (("single-vote", sv), ("both-neutral", both)):
        n, tn, pn, cor = stat(sub)
        print(f"  {tag:<5} {name:<13} n={n:<4} true-neutral={tn:<4} "
              f"predicted-neutral={pn:<4} neutral-correct={cor}")
