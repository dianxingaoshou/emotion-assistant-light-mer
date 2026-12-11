"""Per-condition E0 vs Light-MER on the 1,120-row out-of-fold pool (280 rows / condition).

The 400-row test split only gives 100 rows per condition, which is too few to see a
direction. The OOF pool is sourced-disjoint from both dev and test, and its Light-MER
scores are out-of-fold (never in-sample), so it is the better place to ask "does the
fusion help when modality X is missing?".

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_compare_per_condition_oof.py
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
from emotion_assistant.light_mer_head import LABELS

STUDY = T.STUDY
CONDS = ("complete", "no_audio", "no_text", "no_visual")
IDX = {lb: i for i, lb in enumerate(LABELS)}
from math import comb as C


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
        return {"p": 1.0, "e0_only": 0, "lm_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(C(n, i) for i in range(k + 1)) / 2 ** n)),
            "e0_only": b01, "lm_only": b10}


UNIFORM = {lb: 1 / 3 for lb in LABELS}

test_rows = load_rows("test-expanded-features-full.jsonl")
dev_rows = load_rows("dev-features.jsonl")
orig_rows = load_rows("train-features.jsonl")
test_src = {(r["dataset"], r["source"]) for r in test_rows}
dev_src = {(r["dataset"], r["source"]) for r in dev_rows}
pool_rows = [r for r in orig_rows
             if (r["dataset"], r["source"]) not in test_src
             and (r["dataset"], r["source"]) not in dev_src]

z = np.load(STUDY / "oof-lm-scores.npz", allow_pickle=True)
oof = {tuple(k): v for k, v in zip(z["keys"].tolist(), z["scores"].tolist())}
for r in pool_rows:
    r["plm"] = oof[(r["dataset"], r["id"], r["condition"])]
print(f"pool rows: {len(pool_rows)}")

out = {}
print(f"\n{'cell':<12}{'system':<12}{'n':>5}{'acc':>9}{'P':>9}{'R':>9}{'F1':>9}")
print("-" * 66)
for cond in CONDS:
    sub = [r for r in pool_rows if r["condition"] == cond]
    gold = [IDX[r["truth"]] for r in sub]
    pl = [IDX[max(r["plm"], key=r["plm"].get)] for r in sub]
    pq = [IDX[max(r["pq"], key=r["pq"].get)] if r["pq"] else 0 for r in sub]
    pe = [IDX[max({lb: 0.5 * r["plm"][lb] + 0.5 * (r["pq"] or UNIFORM)[lb]
                   for lb in LABELS}, key=lambda lb: 0.5 * r["plm"][lb]
                        + 0.5 * (r["pq"] or UNIFORM)[lb])] for r in sub]
    ml, mq, me = full_metrics(gold, pl), full_metrics(gold, pq), full_metrics(gold, pe)
    out[cond] = {"lm": ml, "qwen": mq, "e0": me,
                 "mcnemar_e0_vs_lm": mcnemar(list(zip(gold, pe)), list(zip(gold, pl)))}
    for tag, m in (("LM", ml), ("Qwen", mq), ("E0", me)):
        print(f"{cond:<12}{tag:<12}{m['n']:>5}{m['acc']:>9.4f}{m['precision']:>9.4f}"
              f"{m['recall']:>9.4f}{m['macro_f1']:>9.4f}")
    print(f"{'':<12}{'E0-LM':<12}{'':>5}{me['acc']-ml['acc']:>+9.4f}"
          f"{me['precision']-ml['precision']:>+9.4f}{me['recall']-ml['recall']:>+9.4f}"
          f"{me['macro_f1']-ml['macro_f1']:>+9.4f}")
    r = out[cond]["mcnemar_e0_vs_lm"]
    print(f"{'':<12}p={r['p']:.4f}  E0-only {r['e0_only']} / LM-only {r['lm_only']}\n")

p = ROOT / "docs/results/per-condition-oof-vs-lm.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"Saved: {p}")
