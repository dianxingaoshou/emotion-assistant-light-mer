"""Tight collaboration: one classifier that consumes BOTH experts' evidence at once.

Every fusion scheme tested so far operates on the two output probability vectors, so the
only thing it can do is re-route a decision. This script instead trains a single linear
head on the concatenation:

    x = [ z(audio) ‖ z(visual) ‖ z(text) ‖ z(fused) ‖ avail(4) ‖ P_Qwen(3) ]

which lets the weights themselves learn "how much to trust Qwen when text is missing"
instead of estimating a separate alpha per condition. This is the untried collaboration
layer: representation-level, not decision-level.

Evaluated three ways:
  1. source-grouped nested CV on the 1,120-row pool (procedure-level, unbiased)
  2. the 400-row expanded test set, fit on the whole pool
  3. ablations to see where any gain comes from

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_joint_collaboration_head.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS, design_vector, predict_head

STUDY = T.STUDY
CONDS = ("complete", "no_audio", "no_text", "no_visual")
BLOCKS = ("audio", "visual", "text", "fused")
IDX = {lb: i for i, lb in enumerate(LABELS)}
UNIFORM = {lb: 1 / 3 for lb in LABELS}
SEED = 20261211
OUTER, INNER = 5, 3
C_VALUES = (0.001, 0.002, 0.005, 0.01, 0.05, 0.1, 1.0)
from math import comb as Ccomb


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
            "recall": sum(rec) / 3, "macro_f1": sum(f1) / 3}


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "joint_only": 0, "e0_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(Ccomb(n, i) for i in range(k + 1)) / 2 ** n)),
            "joint_only": b01, "e0_only": b10}


def label_of(s):
    return IDX[max(s, key=s.get)]


# ------------------------------------------------------------------ data
head = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
STATS = head["statistics"]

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
print(f"pool rows {len(pool)} | test rows {len(test_rows)}")


# ------------------------------------------------------------------ vectors
def build(rows, use_feats=True, use_qwen=True, qstats=None):
    """qstats=(mean,scale) standardizes the Qwen columns; without it they are on a
    0-1 scale while the four blocks are z-scored, so L2 would effectively ignore them."""
    X = []
    for r in rows:
        parts = []
        if use_feats:
            parts.append(np.asarray(design_vector(r["features"], BLOCKS, STATS),
                                    dtype=np.float64))
        if use_qwen:
            p = r["pq"] or UNIFORM
            parts.append(np.asarray([p[lb] for lb in LABELS], dtype=np.float64))
        X.append(np.concatenate(parts))
    X = np.asarray(X, dtype=np.float64)
    if use_qwen and qstats is not None:
        mean, scale = qstats
        X[:, -3:] = (X[:, -3:] - mean) / scale
    return X


def qwen_stats(rows):
    arr = np.asarray([[ (r["pq"] or UNIFORM)[lb] for lb in LABELS] for r in rows],
                     dtype=np.float64)
    return arr.mean(0), np.where(arr.std(0) >= 1e-6, arr.std(0), 1.0)


def weights_of(rows):
    clips = [(r["dataset"], r["truth"], r["source"], r["id"]) for r in rows]
    mc = Counter(clips)
    ds_lbs, sources, sc_clips = defaultdict(set), defaultdict(set), defaultdict(set)
    for ds, lb, src, clip in mc:
        ds_lbs[ds].add(lb)
        sources[ds, lb].add(src)
        sc_clips[ds, lb, src].add(clip)
    class_mass = {ds: {lb: len(clips) / (len(ds_lbs) * len(inc)) for lb in sorted(inc)}
                  for ds, inc in sorted(ds_lbs.items())}
    return np.asarray([class_mass[ds][lb] / (len(sources[ds, lb])
                       * len(sc_clips[ds, lb, src]) * mc[ds, lb, src, clip])
                       for ds, lb, src, clip in clips], dtype=np.float64)


def fit_predict(Xtr, ytr, wtr, Xte, Cv):
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=Cv, solver="lbfgs", max_iter=4000, tol=1e-7)
        clf.fit(Xtr, ytr, sample_weight=wtr)
    return clf.predict(Xte)


def folds_of(rows, k, seed):
    gs = sorted({(r["dataset"], r["source"]) for r in rows})
    order = np.random.default_rng(seed).permutation(len(gs))
    return {gs[i]: int(order[i]) % k for i in range(len(gs))}


def nested_pool(rows, use_feats=True, use_qwen=True):
    """Source-grouped nested CV: outer 5 for scoring, inner 3 for C."""
    y = np.array([IDX[r["truth"]] for r in rows])
    w = weights_of(rows)
    fold = folds_of(rows, OUTER, SEED)
    fid = np.array([fold[(r["dataset"], r["source"])] for r in rows])
    pred = np.full(len(rows), -1)
    chosen = []
    for f in range(OUTER):
        te = fid == f
        tr = ~te
        if tr.sum() < 10 or te.sum() == 0:
            continue
        qs = qwen_stats([rows[i] for i in np.where(tr)[0]]) if use_qwen else None
        X = build(rows, use_feats, use_qwen, qs)
        # inner CV on the outer-training part
        ifold = folds_of([rows[i] for i in np.where(tr)[0]], INNER, SEED + 1)
        ifid = np.array([ifold[(rows[i]["dataset"], rows[i]["source"])]
                         for i in np.where(tr)[0]])
        best, bestC = None, None
        for Cv in C_VALUES:
            ip = np.full(tr.sum(), -1)
            ok = True
            for g in range(INNER):
                ite = ifid == g
                itr = ~ite
                if itr.sum() < 10 or ite.sum() == 0:
                    ok = False
                    break
                ip[ite] = fit_predict(X[tr][itr], y[tr][itr], w[tr][itr],
                                      X[tr][ite], Cv)
            if not ok:
                continue
            m = metrics(y[tr].tolist(), ip.tolist())["macro_f1"]
            if best is None or m > best:
                best, bestC = m, Cv
        chosen.append(bestC)
        pred[te] = fit_predict(X[tr], y[tr], w[tr], X[te], bestC)
    return y, pred, chosen


# ------------------------------------------------------------------ stage 1: pool
print("\n=== stage 1: source-grouped nested CV on the 1,120-row pool ===")
print(f"{'variant':<34}{'MF1':>9}{'acc':>9}{'P':>9}{'R':>9}   C picked")
print("-" * 84)

variants = {
    "E0 = 0.5·LM + 0.5·Qwen (现方案)": None,
    "联合头：四块 + Qwen 概率": ("f", True, True),
    "四块特征（= LM 线性头）": ("f", True, False),
    "只用 Qwen 概率": ("f", False, True),
}
pool_res = {}
for name, spec in variants.items():
    if spec is None:
        y = [IDX[r["truth"]] for r in pool]
        p = [label_of({lb: 0.5 * r["plm"][lb] + 0.5 * (r["pq"] or UNIFORM)[lb]
                       for lb in LABELS}) for r in pool]
        chosen = []
    else:
        y, p, chosen = nested_pool(pool, spec[1], spec[2])
        keep = p >= 0
        y, p = y[keep], p[keep]
    m = metrics(list(y), list(p))
    pool_res[name] = {"metrics": m, "pred": [int(v) for v in p],
                      "gold": [int(v) for v in y], "C": chosen}
    cs = Counter(chosen)
    cstr = ",".join(f"{k}×{v}" for k, v in sorted(cs.items(), key=lambda kv: kv[0]))
    print(f"{name:<34}{m['macro_f1']:>9.4f}{m['acc']:>9.4f}{m['precision']:>9.4f}"
          f"{m['recall']:>9.4f}   {cstr}")

E0 = pool_res["E0 = 0.5·LM + 0.5·Qwen (现方案)"]
print("\n--- McNemar vs E0 (pool) ---")
for name, v in pool_res.items():
    if name.startswith("E0") or len(v["pred"]) != len(E0["pred"]):
        continue
    r = mcnemar(list(zip(v["gold"], v["pred"])), list(zip(E0["gold"], E0["pred"])))
    print(f"  {name:<34} p={r['p']:.4f} (joint-only {r['joint_only']}, "
          f"E0-only {r['e0_only']})")

# per-condition breakdown of the joint head vs E0
print("\n--- per condition (pool, OOF) ---")
print(f"{'cell':<11}{'E0':>9}{'joint':>9}{'Δ':>9}")
jname = "联合头：四块 + Qwen 概率"
for cond in CONDS:
    idx = [i for i, r in enumerate(pool) if r["condition"] == cond]
    if not idx:
        continue
    g = [E0["gold"][i] for i in idx]
    me = metrics(g, [E0["pred"][i] for i in idx])["macro_f1"]
    mj = metrics(g, [pool_res[jname]["pred"][i] for i in idx])["macro_f1"]
    print(f"{cond:<11}{me:>9.4f}{mj:>9.4f}{mj-me:>+9.4f}")

# ------------------------------------------------------------------ stage 2: test
print("\n=== stage 2: 400-row expanded test set (fit on the whole pool) ===")
Xp = build(pool, True, True)
yp = np.array([IDX[r["truth"]] for r in pool])
wp = weights_of(pool)
Xt = build(test_rows, True, True)
yt = np.array([IDX[r["truth"]] for r in test_rows])
Cfull = Counter(pool_res[jname]["C"]).most_common(1)[0][0] if pool_res[jname]["C"] else 0.002
print(f"  C carried over from nested CV: {Cfull}")
pt = fit_predict(Xp, yp, wp, Xt, Cfull)
lm_t = [label_of(predict_head(r["features"], head)["scores"]) for r in test_rows]
e0_t = [label_of({lb: 0.5 * predict_head(r["features"], head)["scores"][lb]
                  + 0.5 * (r["pq"] or UNIFORM)[lb] for lb in LABELS}) for r in test_rows]
print(f"{'system':<24}{'MF1':>9}{'acc':>9}{'P':>9}{'R':>9}")
print("-" * 60)
for tag, p in (("Light-MER", lm_t), ("E0", e0_t), ("联合头", pt.tolist())):
    m = metrics(yt.tolist(), p)
    print(f"{tag:<24}{m['macro_f1']:>9.4f}{m['acc']:>9.4f}{m['precision']:>9.4f}"
          f"{m['recall']:>9.4f}")
for tag, p in (("joint vs E0", e0_t), ("joint vs Light-MER", lm_t)):
    r = mcnemar(list(zip(yt.tolist(), pt.tolist())), list(zip(yt.tolist(), p)))
    print(f"  McNemar {tag}: p={r['p']:.4f} (+{r['joint_only']}/-{r['e0_only']})")

print("\n--- per condition (test) ---")
for cond in CONDS:
    idx = [i for i, r in enumerate(test_rows) if r["condition"] == cond]
    g = [yt[i] for i in idx]
    me = metrics(g, [e0_t[i] for i in idx])["macro_f1"]
    mj = metrics(g, [int(pt[i]) for i in idx])["macro_f1"]
    print(f"{cond:<11}{me:>9.4f}{mj:>9.4f}{mj-me:>+9.4f}")

out = {
    "pool": {k: {"metrics": v["metrics"], "C": v["C"]} for k, v in pool_res.items()},
    "test": {
        "Light-MER": metrics(yt.tolist(), lm_t),
        "E0": metrics(yt.tolist(), e0_t),
        "joint": metrics(yt.tolist(), pt.tolist()),
        "C_used": Cfull,
    },
}
p = ROOT / "docs/results/joint-collaboration-head.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
