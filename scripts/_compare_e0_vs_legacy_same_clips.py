"""Head-to-head: E0 vs the legacy pipeline on identical clips.

The two systems have so far been reported on different cohorts, so their numbers were
never comparable:

    E0        scored on docs/results (100 clips x 4 = 400 rows, CH-SIMS + CMMA)
    legacy    scored on MER2023 (411 clips x 4 = 1,640 rows)

60 clips (240 rows) appear in both light-test.jsonl and test-expanded-features-full.jsonl,
so a genuine comparison is possible there. Verified beforehand:
  - `head` equals predict_head(head.json) on 168/240 rows (same small head)
  - `legacy` does NOT equal `baseline.scores` (0/240; mean max-abs diff .400)
so the two systems differ in the teacher component, not just in naming.

E0      = 0.5 * LM head(head_features) + 0.5 * Qwen(baseline.scores)
legacy  = 0.5 * head                 + 0.5 * legacy teacher

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_compare_e0_vs_legacy_same_clips.py
"""
import json, sys
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

from emotion_assistant.light_mer_head import LABELS, predict_head
from emotion_assistant.light_mer_legacy_fusion import protect_neutral

STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
CONDS = ("complete", "no_audio", "no_text", "no_visual")
IDX = {lb: i for i, lb in enumerate(LABELS)}
NEG, NEU, POS = 0, 1, 2
from math import comb as Ccomb


def load(p):
    d = {}
    with Path(p).open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            d[(r["dataset"], r["id"], r["condition"])] = r
    return d


def vec(d):
    sc = d["scores"] if "scores" in d else d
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


head = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
lt = load(STUDY / "legacy-fusion/light-test.jsonl")
tt = load(STUDY / "legacy-fusion/teacher-test.jsonl")
ex = load(STUDY / "test-expanded-features-full.jsonl")

keys = sorted(k for k in ex if k in lt and k in tt)
print(f"shared rows: {len(keys)}  clips: {len({(k[0], k[1]) for k in keys})}")
print(f"datasets: {dict(Counter(k[0] for k in keys))}")
print(f"conditions: {dict(Counter(k[2] for k in keys))}")
print(f"truth: {dict(Counter(ex[k]['truth'] for k in keys))}")

rows = []
for k in keys:
    e, l, t = ex[k], lt[k], tt[k]
    feats = {fk: np.asarray(fv, dtype=np.float64)
             for fk, fv in (e["baseline"].get("head_features") or {}).items()}
    p_lm = vec(predict_head(feats, head)["scores"])
    base = e["baseline"]["scores"]
    if base and sum(base.values()) > 1e-12:
        p_q = np.asarray([float(base[lb]) for lb in LABELS])
        p_q = p_q / p_q.sum()
    else:
        p_q = np.asarray([1 / 3] * 3)
    v_head = vec(l["head"])
    v_leg = vec(t["legacy"])
    fused = 0.5 * v_head + 0.5 * v_leg
    fused = fused / fused.sum()
    rows.append({
        "key": k, "truth": IDX[e["truth"]],
        "e0": 0.5 * p_lm + 0.5 * p_q,
        "lm": p_lm, "qwen": p_q,
        "head": v_head, "legacy": v_leg, "fused": fused,
        "legacy_d": t["legacy"], "head_d": l["head"], "light_d": l["light"],
    })

SYS = {}
SYS["E0 = 0.5·LightMER + 0.5·Qwen"] = [int(np.argmax(r["e0"])) for r in rows]
SYS["旧教师融合 = 0.5·head + 0.5·legacy"] = [int(np.argmax(r["fused"])) for r in rows]
def guarded_of(r):
    blended = {"status": "ok", "label": LABELS[int(np.argmax(r["fused"]))],
               "scores": {lb: float(r["fused"][i]) for i, lb in enumerate(LABELS)}}
    return int(np.argmax(vec(protect_neutral(blended, r["light_d"], r["head_d"], 0.5))))


SYS["旧教师融合 + 固定保护"] = [guarded_of(r) for r in rows]
SYS["Light-MER 单独"] = [int(np.argmax(r["lm"])) for r in rows]
SYS["Qwen 单独"] = [int(np.argmax(r["qwen"])) for r in rows]
SYS["Light-MER 头单独"] = [int(np.argmax(r["head"])) for r in rows]
SYS["旧教师单独"] = [int(np.argmax(r["legacy"])) for r in rows]

gold = [r["truth"] for r in rows]
print("\n=== same 240 rows ===")
print(f"  {'system':<34}{'acc':>9}{'MF1':>9}{'negR':>9}{'neuR':>9}{'posR':>9}")
print("  " + "-" * 80)
res = {}
for name, p in SYS.items():
    m = metrics(gold, p)
    res[name] = m
    print(f"  {name:<34}{m['acc']:>9.4f}{m['macro_f1']:>9.4f}{m['neg_r']:>9.4f}"
          f"{m['neu_r']:>9.4f}{m['pos_r']:>9.4f}")

r_ = mcnemar(list(zip(gold, SYS["E0 = 0.5·LightMER + 0.5·Qwen"])),
             list(zip(gold, SYS["旧教师融合 = 0.5·head + 0.5·legacy"])))
print(f"\n  McNemar E0 vs 旧教师融合: p={r_['p']:.4f} "
      f"(E0-only {r_['a_only']}, legacy-only {r_['b_only']})")

print("\n=== per condition (MF1) ===")
print(f"  {'cell':<11}{'n':>5}{'E0':>9}{'旧教师融合':>12}{'Δ':>9}")
print("  " + "-" * 48)
per = {}
for cond in CONDS:
    idx = [i for i, r in enumerate(rows) if r["key"][2] == cond]
    if not idx:
        continue
    g = [gold[i] for i in idx]
    a = metrics(g, [SYS["E0 = 0.5·LightMER + 0.5·Qwen"][i] for i in idx])["macro_f1"]
    b = metrics(g, [SYS["旧教师融合 = 0.5·head + 0.5·legacy"][i] for i in idx])["macro_f1"]
    per[cond] = {"n": len(idx), "e0": a, "legacy": b}
    print(f"  {cond:<11}{len(idx):>5}{a:>9.4f}{b:>12.4f}{b-a:>+9.4f}")

print("\n=== per dataset (MF1) ===")
for ds in sorted({r["key"][0] for r in rows}):
    idx = [i for i, r in enumerate(rows) if r["key"][0] == ds]
    g = [gold[i] for i in idx]
    a = metrics(g, [SYS["E0 = 0.5·LightMER + 0.5·Qwen"][i] for i in idx])["macro_f1"]
    b = metrics(g, [SYS["旧教师融合 = 0.5·head + 0.5·legacy"][i] for i in idx])["macro_f1"]
    print(f"  {ds:<10} n={len(idx):<4} E0 {a:.4f}  旧教师融合 {b:.4f}  Δ {b-a:+.4f}")

out = {"n_rows": len(rows), "n_clips": len({(k[0], k[1]) for k in keys}),
       "overall": res,
       "mcnemar_e0_vs_legacy": r_,
       "per_condition": per}
p = ROOT / "docs/results/e0-vs-legacy-same-clips.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
