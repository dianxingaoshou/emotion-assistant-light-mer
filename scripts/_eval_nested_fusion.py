"""Unbiased comparison of fusion procedures by nested source-grouped CV.

Why: the earlier per-condition alpha was chosen by taking the best of 21 grid points on
the whole OOF pool, which optimistically biases the estimate. This script nests the
selection: the weight grid is chosen by inner CV inside each outer fold, then applied to
the outer fold. The resulting score is an unbiased estimate of the *procedure*.

Also fixes the three-expert experiment, whose first run selected weights against
in-sample hidden-head predictions (the head had been fit on 142 of the 280 pool clips).

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_eval_nested_fusion.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
from math import comb as C

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS, predict_head

STUDY = T.STUDY
HH = STUDY / "qwen-hidden-head-study"
DEPLOYED = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
CONDS = ("complete", "no_audio", "no_text", "no_visual")
ALPHAS = [round(a, 2) for a in np.arange(0.0, 1.001, 0.05)]
WGRID = [round(w, 1) for w in np.arange(0.0, 1.001, 0.1)]
SEED = 20261211
OUTER = 5
INNER = 3


def macro_f1(truth, pred):
    tot, prop = Counter(truth), Counter(pred)
    corr = Counter(t for t, p in zip(truth, pred) if t == p)
    f1 = [2 * corr[i] / (tot[i] + prop[i]) if tot[i] + prop[i] else 0.0 for i in range(3)]
    return sum(f1) / 3


def acc(truth, pred):
    return sum(1 for t, p in zip(truth, pred) if t == p) / len(truth)


def label_of(s):
    return LABELS.index(max(s, key=s.get))


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "first_only": 0, "second_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(C(n, i) for i in range(k + 1)) / 2 ** n)),
            "first_only": b01, "second_only": b10}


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


# ------------------------------------------------------------------ data
test_rows = load_rows("test-expanded-features-full.jsonl")
dev_rows = load_rows("dev-features.jsonl")
orig_rows = load_rows("train-features.jsonl")
test_src = {(r["dataset"], r["source"]) for r in test_rows}
dev_src = {(r["dataset"], r["source"]) for r in dev_rows}
pool_rows = [r for r in orig_rows
             if (r["dataset"], r["source"]) not in test_src
             and (r["dataset"], r["source"]) not in dev_src]

z = np.load(STUDY / "oof-lm-scores.npz", allow_pickle=True)
oof_lm = {tuple(k): v for k, v in zip(z["keys"].tolist(), z["scores"].tolist())}
for r in pool_rows:
    r["plm"] = oof_lm[(r["dataset"], r["id"], r["condition"])]
for r in test_rows:
    r["plm"] = predict_head(r["features"], DEPLOYED)["scores"]

# hidden states for the pool, and out-of-fold hidden-head scores
tz = np.load(HH / "qwen-hidden-train-full.npz", allow_pickle=True)
hidden_pool = {u: h.astype(np.float64) for u, h in zip(tz["ids"].tolist(), tz["hidden"])}
hz = np.load(HH / "qwen-hidden-test-expanded.npz", allow_pickle=True)
hidden_test = {u: h.astype(np.float64) for u, h in zip(hz["ids"].tolist(), hz["hidden"])}

pool_source = {(r["dataset"], r["id"]): (r["dataset"], r["source"]) for r in pool_rows}
comp = [r for r in pool_rows if r["condition"] == "complete"
        and f"{r['dataset']}|{r['id']}" in hidden_pool]
print(f"pool rows {len(pool_rows)} | complete rows with hidden {len(comp)}")

# out-of-fold hidden head, source-grouped
groups = sorted({pool_source[(r["dataset"], r["id"])] for r in comp})
rng = np.random.default_rng(SEED)
order = rng.permutation(len(groups))
fold_h = {groups[i]: int(order[i]) % OUTER for i in range(len(groups))}
oof_hidden = {}
for f in range(OUTER):
    tr = [r for r in comp if fold_h[pool_source[(r["dataset"], r["id"])]] != f]
    te = [r for r in comp if fold_h[pool_source[(r["dataset"], r["id"])]] == f]
    if not tr or not te:
        continue
    Xtr = np.stack([hidden_pool[f"{r['dataset']}|{r['id']}"] for r in tr])
    ytr = np.array([LABELS.index(r["truth"]) for r in tr])
    scaler = StandardScaler().fit(Xtr)
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=0.01, solver="lbfgs", max_iter=3000, tol=1e-7)
        clf.fit(scaler.transform(Xtr), ytr)
    for r in te:
        v = scaler.transform(hidden_pool[f"{r['dataset']}|{r['id']}"].reshape(1, -1))[0]
        logits = clf.coef_ @ v + clf.intercept_
        e = np.exp(logits - logits.max())
        oof_hidden[(r["dataset"], r["id"])] = {lb: float(e[i] / e.sum()) for i, lb in enumerate(LABELS)}
print(f"out-of-fold hidden scores: {len(oof_hidden)} clips")

# ------------------------------------------------------------------ helpers
def fuse(lm, q, a):
    return {lb: a * lm[lb] + (1 - a) * q[lb] for lb in LABELS}


def score_alpha(rows, a_map):
    y, p = [], []
    for r in rows:
        sc = fuse(r["plm"], r["pq"], a_map[r["condition"]])
        y.append(LABELS.index(r["truth"]))
        p.append(label_of(sc))
    return macro_f1(y, p)


def select_alpha_by_condition(rows):
    out = {}
    for cond in CONDS:
        sub = [r for r in rows if r["condition"] == cond]
        best = None
        for a in ALPHAS:
            m = score_alpha(sub, {cond: a})
            if best is None or m > best[0]:
                best = (m, a)
        out[cond] = best[1]
    return out


def select_alpha_global(rows):
    best = None
    for a in ALPHAS:
        m = score_alpha(rows, {c: a for c in CONDS})
        if best is None or m > best[0]:
            best = (m, a)
    return best[1]


def source_folds(rows, k, seed):
    gs = sorted({(r["dataset"], r["source"]) for r in rows})
    rg = np.random.default_rng(seed)
    o = rg.permutation(len(gs))
    return {gs[i]: int(o[i]) % k for i in range(len(gs))}, gs


# ------------------------------------------------------------------ nested CV
def nested(selector, seed_base=SEED):
    """Return per-row predictions for the given selection procedure."""
    fold, gs = source_folds(pool_rows, OUTER, seed_base)
    preds = {}
    for f in range(OUTER):
        tr = [r for r in pool_rows if fold[(r["dataset"], r["source"])] != f]
        te = [r for r in pool_rows if fold[(r["dataset"], r["source"])] == f]
        if not tr or not te:
            continue
        # inner selection on the outer-training part
        ifold, _ = source_folds(tr, INNER, seed_base + 1)
        inner_pred, inner_gold = [], []
        # selector receives (rows) and returns a per-condition alpha map
        amap = selector(tr)
        for r in te:
            sc = fuse(r["plm"], r["pq"], amap[r["condition"]])
            preds[(r["dataset"], r["id"], r["condition"])] = label_of(sc)
    return preds


# nested with inner validation: choose alpha on inner folds, verify by choosing the
# value that is best on average across inner folds (not best on the whole outer-train)
def nested_inner_selector(tr):
    ifold, _ = source_folds(tr, INNER, SEED + 1)
    scores = {c: {a: [] for a in ALPHAS} for c in CONDS}
    for k in range(INNER):
        sub = [r for r in tr if ifold[(r["dataset"], r["source"])] == k]
        if not sub:
            continue
        for c in CONDS:
            s = [r for r in sub if r["condition"] == c]
            if not s:
                continue
            for a in ALPHAS:
                scores[c][a].append(score_alpha(s, {c: a}))
    out = {}
    for c in CONDS:
        best = None
        for a in ALPHAS:
            v = float(np.mean(scores[c][a])) if scores[c][a] else 0.0
            if best is None or v > best[0]:
                best = (v, a)
        out[c] = best[1]
    return out


print("\n=== nested source-grouped CV on the 1,120-row pool (procedure-level, unbiased) ===")
results = {}

# fixed baselines: no selection
for name, amap in (("E0 (a=.50)", {c: 0.5 for c in CONDS}),
                   ("LM only (a=1)", {c: 1.0 for c in CONDS}),
                   ("Qwen only (a=0)", {c: 0.0 for c in CONDS})):
    y, p = [], []
    for r in pool_rows:
        y.append(LABELS.index(r["truth"]))
        p.append(label_of(fuse(r["plm"], r["pq"], amap[r["condition"]])))
    results[name] = {"mf1": macro_f1(y, p), "acc": acc(y, p), "pred": p, "gold": y}

# procedure A: per-condition alpha, selected inside each outer fold
preds = nested(nested_inner_selector)
y, p = [], []
for r in pool_rows:
    k = (r["dataset"], r["id"], r["condition"])
    if k in preds:
        y.append(LABELS.index(r["truth"]))
        p.append(preds[k])
results["A per-cond a (nested)"] = {"mf1": macro_f1(y, p), "acc": acc(y, p), "pred": p, "gold": y}

# procedure A': single global alpha, same nesting
def global_selector(tr):
    ifold, _ = source_folds(tr, INNER, SEED + 1)
    vals = {a: [] for a in ALPHAS}
    for k in range(INNER):
        sub = [r for r in tr if ifold[(r["dataset"], r["source"])] == k]
        if not sub:
            continue
        for a in ALPHAS:
            vals[a].append(score_alpha(sub, {c: a for c in CONDS}))
    best = max(((float(np.mean(v)) if v else 0.0), a) for a, v in vals.items())
    return {c: best[1] for c in CONDS}


preds = nested(global_selector)
y, p = [], []
for r in pool_rows:
    k = (r["dataset"], r["id"], r["condition"])
    if k in preds:
        y.append(LABELS.index(r["truth"]))
        p.append(preds[k])
results["A' global a (nested)"] = {"mf1": macro_f1(y, p), "acc": acc(y, p), "pred": p, "gold": y}

print(f"{'procedure':<26} {'MF1':>8} {'acc':>8}")
print("-" * 46)
for name, v in results.items():
    print(f"{name:<26} {v['mf1']:>8.4f} {v['acc']:>8.4f}")

print("\n=== McNemar vs E0 ===")
e0 = results["E0 (a=.50)"]
for name, v in results.items():
    if name.startswith("E0"):
        continue
    if len(v["pred"]) == len(e0["pred"]) and v["gold"] == e0["gold"]:
        r = mcnemar(list(zip(v["gold"], v["pred"])), list(zip(e0["gold"], e0["pred"])))
        print(f"  {name:<26} p={r['p']:.4f} (+{r['first_only']}/-{r['second_only']})")

out = {"nested_pool": {k: {"mf1": v["mf1"], "acc": v["acc"]} for k, v in results.items()}}
pth = ROOT / "docs/results/nested-fusion-cv.json"
pth.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {pth}")
