"""Targeted neutral protection: can a legitimate (no-label) gate approach the oracle?

The oracle in _tiered_neutral_legacy.py protects only rows whose *true* label is neutral,
so it is a ceiling, not a system: it uses the answer key at inference time. Its value is
(.7854 acc / .7122 MF1) - i.e. a perfect neutral detector would be worth +.0777 MF1 over
keeping protection off entirely.

This script replaces the answer key with a detector built only from scores available at
inference:

    gate(r) = P(truth == neutral | light, head, legacy, unguarded scores, gap, votes)

Protection is applied exactly where the oracle applies it - gate says neutral AND at
least one component votes neutral - so the two differ only in how "is this really neutral"
is decided. Source-grouped nested CV: all four conditions of a clip stay in one fold, the
classifier strength and the probability threshold are chosen on inner folds only.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_targeted_neutral_gate.py
"""
import json, sys
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / ".runtime/publish/qwen-review-guard-release"
sys.path.insert(0, str(RELEASE))

from emotion_assistant.light_mer_legacy_fusion import LABELS, protect_neutral

CAPTURE = ROOT / ".runtime/uemo-d1/light-mer-stage2/mer2023-negative-guard/capture/guarded-baseline.jsonl"
CONDS = ("complete", "no_visual", "no_audio", "no_text")
IDX = {lb: i for i, lb in enumerate(LABELS)}
NEG, NEU, POS = 0, 1, 2
SEED = 20261211
OUTER, INNER = 5, 3
C_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
T_GRID = [round(x, 2) for x in np.arange(0.10, 0.91, 0.05)]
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
    sc = d["scores"]
    v = np.asarray([float(sc[lb]) for lb in LABELS])
    s = v.sum()
    return v / s if s > 0 else np.asarray([1 / 3] * 3)


def ent(p):
    p = np.clip(p, 1e-12, 1)
    return float(-np.sum(p * np.log(p)) / np.log(3))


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
for r in rows:
    for k in ("light", "head", "legacy", "unguarded", "guarded"):
        r["v_" + k] = vec(r[k])
    r["votes"] = int(np.argmax(r["v_light"]) == NEU) + int(np.argmax(r["v_head"]) == NEU)
    r["gap"] = float(max(r["v_unguarded"][NEG], r["v_unguarded"][POS]) - r["v_unguarded"][NEU])
    r["y"] = IDX[r["truth"]]
print(f"rows {len(rows)} | neutral {sum(1 for r in rows if r['y'] == NEU)} "
      f"({sum(1 for r in rows if r['y'] == NEU)/len(rows):.1%})")
print(f"clips {len({r['source'] for r in rows})}")


def features(r):
    v = np.concatenate([r["v_light"], r["v_head"], r["v_legacy"], r["v_unguarded"]])
    extra = np.asarray([
        r["gap"], float(r["votes"]),
        float(np.argmax(r["v_legacy"]) == NEU),
        ent(r["v_light"]), ent(r["v_head"]), ent(r["v_unguarded"]),
        float(np.max(r["v_unguarded"])),
        float(r["v_unguarded"][NEU]),
        float(r["v_light"][NEU] - r["v_head"][NEU]),
    ])
    cond = np.asarray([1.0 if r["condition"] == c else 0.0 for c in CONDS])
    return np.concatenate([v, extra, cond])


def protected(r, strength=0.5):
    return vec(protect_neutral(r["unguarded"], r["light"], r["head"], strength))


def apply_gate(r, p_neu, thr):
    """Protect when the detector says neutral and a component already votes neutral."""
    if p_neu >= thr and r["votes"] >= 1:
        return int(np.argmax(protected(r)))
    return int(np.argmax(r["v_unguarded"]))


def source_folds(rows_, k, seed):
    gs = sorted({r["source"] for r in rows_})
    order = np.random.default_rng(seed).permutation(len(gs))
    return {gs[i]: int(order[i]) % k for i in range(len(gs))}


# ------------------------------------------------------------------ fixed systems
print("\n=== reference systems (all 1,640 rows) ===")
REF = {}
for tag, fn in (("无保护 unguarded", lambda r: int(np.argmax(r["v_unguarded"]))),
                ("固定保护 fixed", lambda r: int(np.argmax(r["v_guarded"]))),
                ("完美定向（上界，用标签）",
                 lambda r: int(np.argmax(protected(r))) if r["y"] == NEU and r["votes"] >= 1
                 else int(np.argmax(r["v_unguarded"])))):
    p = [fn(r) for r in rows]
    REF[tag] = p
    m = metrics([r["y"] for r in rows], p)
    print(f"  {tag:<26} acc {m['acc']:.4f}  MF1 {m['macro_f1']:.4f}  "
          f"negR {m['neg_r']:.4f}  neuR {m['neu_r']:.4f}  posR {m['pos_r']:.4f}")

# ------------------------------------------------------------------ learned gate
print("\n=== learned gate: source-grouped nested CV (clip-level folds) ===")
X = np.stack([features(r) for r in rows])
y = np.asarray([r["y"] for r in rows])
flag = np.asarray([1 if r["y"] == NEU else 0 for r in rows])
fold = source_folds(rows, OUTER, SEED)
fid = np.asarray([fold[r["source"]] for r in rows])

pred = np.full(len(rows), -1)
pneu_all = np.full(len(rows), np.nan)
picks = []
for f in range(OUTER):
    te, tr = fid == f, fid != f
    if tr.sum() < 40 or te.sum() == 0:
        continue
    ifold = source_folds([rows[i] for i in np.where(tr)[0]], INNER, SEED + 1)
    sub_idx = np.where(tr)[0]
    ifid = np.asarray([ifold[rows[i]["source"]] for i in sub_idx])
    best = (-1.0, None, None)
    for Cv in C_GRID:
        inner_p = np.full(tr.sum(), np.nan)
        for g in range(INNER):
            ite, itr = ifid == g, ifid != g
            if itr.sum() < 30 or ite.sum() == 0:
                continue
            with threadpool_limits(limits=2):
                clf = LogisticRegression(C=Cv, class_weight="balanced",
                                         solver="lbfgs", max_iter=4000)
                clf.fit(X[sub_idx][itr], flag[sub_idx][itr])
            inner_p[ite] = clf.predict_proba(X[sub_idx][ite])[:, 1]
        ok = ~np.isnan(inner_p)
        if ok.sum() < 100:
            continue
        gold_in = [rows[i]["y"] for i in sub_idx[ok]]
        for thr in T_GRID:
            gp = [apply_gate(rows[i], pp, thr)
                  for i, pp in zip(sub_idx[ok], inner_p[ok])]
            m = metrics(gold_in, gp)["macro_f1"]
            if m > best[0]:
                best = (m, Cv, thr)
    if best[1] is None:
        continue
    picks.append((best[1], best[2], best[0]))
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=best[1], class_weight="balanced",
                                 solver="lbfgs", max_iter=4000)
        clf.fit(X[tr], flag[tr])
    pte = clf.predict_proba(X[te])[:, 1]
    pneu_all[te] = pte
    for i, pp in zip(np.where(te)[0], pte):
        pred[i] = apply_gate(rows[i], pp, best[2])

got = pred >= 0
print("  per-fold picks (C, threshold, in-fold MF1):")
for c, t, m in picks:
    print(f"    C={c:<6} thr={t:<5} in-fold MF1 {m:.4f}")

gold_g = [rows[i]["y"] for i in np.where(got)[0]]
pred_g = pred[got].tolist()
m_gate = metrics(gold_g, pred_g)
print(f"\n  {'system':<26}{'acc':>9}{'MF1':>9}{'negR':>9}{'neuR':>9}{'posR':>9}")
print("  " + "-" * 72)
for tag, p in (("无保护 unguarded", [int(np.argmax(rows[i]["v_unguarded"])) for i in np.where(got)[0]]),
               ("固定保护 fixed", [int(np.argmax(rows[i]["v_guarded"])) for i in np.where(got)[0]]),
               ("学习门控 learned gate", pred_g),
               ("完美定向（上界）",
                [int(np.argmax(protected(rows[i]))) if rows[i]["y"] == NEU and rows[i]["votes"] >= 1
                 else int(np.argmax(rows[i]["v_unguarded"])) for i in np.where(got)[0]])):
    m = metrics(gold_g, p)
    print(f"  {tag:<26}{m['acc']:>9.4f}{m['macro_f1']:>9.4f}{m['neg_r']:>9.4f}"
          f"{m['neu_r']:>9.4f}{m['pos_r']:>9.4f}")

ung_g = [int(np.argmax(rows[i]["v_unguarded"])) for i in np.where(got)[0]]
fix_g = [int(np.argmax(rows[i]["v_guarded"])) for i in np.where(got)[0]]
orc_g = [int(np.argmax(protected(rows[i]))) if rows[i]["y"] == NEU and rows[i]["votes"] >= 1
         else int(np.argmax(rows[i]["v_unguarded"])) for i in np.where(got)[0]]
for tag, p in (("gate vs 无保护", ung_g), ("gate vs 固定", fix_g), ("gate vs 上界", orc_g)):
    r_ = mcnemar(list(zip(gold_g, pred_g)), list(zip(gold_g, p)))
    print(f"  McNemar {tag:<16} p={r_['p']:.4f} (+{r_['a_only']}/-{r_['b_only']})")

# ------------------------------------------------------------------ how much headroom
m_un = metrics(gold_g, ung_g)
m_fx = metrics(gold_g, fix_g)
m_or = metrics(gold_g, orc_g)
print("\n=== headroom captured ===")
span = m_or["macro_f1"] - m_un["macro_f1"]
take = m_gate["macro_f1"] - m_un["macro_f1"]
print(f"  无保护 -> 上界   MF1 {m_un['macro_f1']:.4f} -> {m_or['macro_f1']:.4f} "
      f"(+{span:.4f})")
print(f"  无保护 -> 门控   MF1 {m_un['macro_f1']:.4f} -> {m_gate['macro_f1']:.4f} "
      f"(+{take:.4f})")
print(f"  捕获比例        {take/span:.1%}" if span else "  span zero")
print(f"  固定保护作为对照 MF1 {m_fx['macro_f1']:.4f} "
      f"({(m_fx['macro_f1']-m_un['macro_f1'])/span:.1%} of span)")

# ------------------------------------------------------------------ detector quality
print("\n=== neutral detector quality (out-of-fold) ===")
ok = ~np.isnan(pneu_all)
true_neu = np.asarray([rows[i]["y"] == NEU for i in np.where(ok)[0]])
sc = pneu_all[ok]
order = np.argsort(-sc)
for q in (0.05, 0.10, 0.20, 0.30):
    k = max(1, int(len(sc) * q))
    sel = order[:k]
    print(f"  top {q:.0%} by P(neutral): {true_neu[sel].mean():.1%} actually neutral "
          f"(base rate {true_neu.mean():.1%})")

out = {"reference": {k: metrics([r["y"] for r in rows], v) for k, v in REF.items()},
       "gate": m_gate, "picks": [{"C": c, "threshold": t, "in_fold_mf1": m} for c, t, m in picks],
       "headroom": {"unguarded": m_un, "fixed": m_fx, "oracle": m_or, "gate": m_gate,
                    "span": span, "captured": take},
       "mcnemar": {"gate_vs_unguarded": mcnemar(list(zip(gold_g, pred_g)),
                                                list(zip(gold_g, ung_g))),
                   "gate_vs_fixed": mcnemar(list(zip(gold_g, pred_g)),
                                            list(zip(gold_g, fix_g))),
                   "gate_vs_oracle": mcnemar(list(zip(gold_g, pred_g)),
                                             list(zip(gold_g, orc_g)))}}
p = ROOT / "docs/results/targeted-neutral-gate.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
