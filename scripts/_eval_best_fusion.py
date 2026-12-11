"""What is the best way to fuse Light-MER with Qwen under each input condition?

Tests the two fusion designs that were never tried, selecting on out-of-fold data and
evaluating once on the expanded test set.

A. Per-condition fusion weight: P = a*LM + (1-a)*Qwen, one alpha per input condition
   (the deployed E0 fixes a = 0.5 everywhere and was never tuned).
B. Per-condition Light-MER head: a head specialised to the blocks that condition keeps.
C. Three-expert convex weights on complete input: LM, Qwen and the hidden-state head.

Selection: 5-fold source-grouped OOF on the 1,120-row training pool (228 source groups,
disjoint from test and dev). Test is touched once, after selection.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_eval_best_fusion.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from math import comb as C

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS, predict_head, design_vector

STUDY = T.STUDY
HH = STUDY / "qwen-hidden-head-study"
DEPLOYED = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
CONDS = ("complete", "no_audio", "no_text", "no_visual")
ALPHAS = [round(a, 2) for a in np.arange(0.0, 1.001, 0.05)]
SEED = 20261211
K = 5
C_VALUES = (0.002, 0.01, 0.05, 0.25)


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


def macro_f1(truth, pred):
    tot, prop = Counter(truth), Counter(pred)
    corr = Counter(t for t, p in zip(truth, pred) if t == p)
    f1 = [2 * corr[i] / (tot[i] + prop[i]) if tot[i] + prop[i] else 0.0 for i in range(3)]
    return sum(f1) / 3


def acc(truth, pred):
    return sum(1 for t, p in zip(truth, pred) if t == p) / len(truth)


def per_cond(rows, predict_fn):
    """predict_fn(row, cond) -> (gold_idx, pred_idx)"""
    out = defaultdict(list)
    for r in rows:
        out[r["condition"]].append(predict_fn(r))
    return out


def summarize(per):
    res = {}
    for cond in CONDS:
        pairs = per[cond]
        t = [p[0] for p in pairs]
        p = [p[1] for p in pairs]
        res[cond] = {"n": len(pairs), "mf1": macro_f1(t, p), "acc": acc(t, p)}
    res["mean"] = {
        "mf1": float(np.mean([res[c]["mf1"] for c in CONDS])),
        "acc": float(np.mean([res[c]["acc"] for c in CONDS])),
    }
    return res


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "first_only": 0, "second_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(C(n, i) for i in range(k + 1)) / 2 ** n)),
            "first_only": b01, "second_only": b10}


def label_of(scores):
    return LABELS.index(max(scores, key=scores.get))


# ------------------------------------------------------------------ pools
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

print(f"pool rows: {len(pool_rows)} ({len({(r['dataset'], r['id']) for r in pool_rows})} clips, "
      f"{len({(r['dataset'], r['source']) for r in pool_rows})} source groups)")
print(f"test rows: {len(test_rows)}")

truth_pool = defaultdict(list)
for r in pool_rows:
    truth_pool[r["condition"]].append(LABELS.index(r["truth"]))

# ================================================================== A
print("\n=== A. per-condition fusion weight  a*LM + (1-a)*Qwen ===")
curves = {}
for cond in CONDS:
    rows = [r for r in pool_rows if r["condition"] == cond]
    y = [LABELS.index(r["truth"]) for r in rows]
    curve = []
    for a in ALPHAS:
        pred = [label_of({lb: a * r["plm"][lb] + (1 - a) * r["pq"][lb] for lb in LABELS}) for r in rows]
        curve.append(macro_f1(y, pred))
    curves[cond] = curve
    best_i = int(np.argmax(curve))
    print(f"  {cond:<11} best a={ALPHAS[best_i]:.2f} OOF MF1={curve[best_i]:.4f} "
          f"| a=0.50 -> {curve[ALPHAS.index(0.5)]:.4f} | a=1.0 -> {curve[-1]:.4f}")

alpha_cond = {cond: ALPHAS[int(np.argmax(curves[cond]))] for cond in CONDS}

# global alpha (one weight everywhere)
glob = [float(np.mean([curves[c][i] for c in CONDS])) for i in range(len(ALPHAS))]
alpha_global = ALPHAS[int(np.argmax(glob))]
print(f"  global best a={alpha_global:.2f} OOF MF1={max(glob):.4f} "
      f"| a=0.50 -> {glob[ALPHAS.index(0.5)]:.4f}")

# ================================================================== B
print("\n=== B. per-condition Light-MER head (blocks kept by that condition) ===")


def make_profile(rows, blocks, C_value):
    stats = T.train_statistics(rows)
    blocks = tuple(b for b in blocks if b in stats)
    idx, X = T.design(rows, blocks, stats)
    anchors = T.complete_targets(rows)
    x, y, w, _, _ = T.training_batch(X, idx, rows, anchors, 0.0)
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=C_value, solver="lbfgs", max_iter=3000, tol=1e-7)
        clf.fit(x, y, sample_weight=w)
    return {"blocks": blocks, "stats": stats, "coef": clf.coef_, "inter": clf.intercept_}


def predict_profile(features, prof):
    blocks = prof["blocks"]
    if not any(b in features for b in blocks):
        return None
    vec = np.asarray(design_vector(features, blocks, prof["stats"]), dtype=np.float64)
    logits = prof["coef"] @ vec + prof["inter"]
    return int(np.argmax(logits))


all_blocks = ("audio", "visual", "text", "fused")
block_heads, block_scores = {}, {}
for cond in CONDS:
    rows = [r for r in pool_rows if r["condition"] == cond]
    # blocks present for this condition
    present = set()
    for r in rows:
        present |= set(r["features"])
    blocks = tuple(b for b in all_blocks if b in present)
    groups = sorted({(r["dataset"], r["source"]) for r in rows})
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(groups))
    fold = {groups[i]: int(order[i]) % K for i in range(len(groups))}
    best = None
    for c in C_VALUES:
        preds = {}
        for f in range(K):
            tr = [r for r in rows if fold[(r["dataset"], r["source"])] != f]
            te = [r for r in rows if fold[(r["dataset"], r["source"])] == f]
            if not tr or not te:
                continue
            prof = make_profile(tr, blocks, c)
            for r in te:
                p = predict_profile(r["features"], prof)
                preds[(r["dataset"], r["id"])] = (LABELS.index(r["truth"]), p if p is not None else 1)
        if len(preds) < len(rows) * 0.9:
            continue
        y = [v[0] for v in preds.values()]
        p = [v[1] for v in preds.values()]
        m = macro_f1(y, p)
        if best is None or m > best[0]:
            best = (m, c)
    block_scores[cond] = {"blocks": list(blocks), "C": best[1], "oof_mf1": best[0]}
    print(f"  {cond:<11} blocks={list(blocks)} C={best[1]} OOF MF1={best[0]:.4f}")
    block_heads[cond] = make_profile(rows, blocks, best[1])

# ================================================================== C
print("\n=== C. three-expert convex weights on complete input ===")
hz = np.load(HH / "qwen-hidden-test-expanded.npz", allow_pickle=True)
hidden_test = {u: h.astype(np.float64) for u, h in zip(hz["ids"].tolist(), hz["hidden"])}
tz = np.load(HH / "qwen-hidden-train-full.npz", allow_pickle=True)
hidden_train = {u: h.astype(np.float64) for u, h in zip(tz["ids"].tolist(), tz["hidden"])}
head_hh = json.loads((HH / "qwen-hidden-head.json").read_text(encoding="utf-8"))


def hh_scores(vec):
    zz = (vec - np.asarray(head_hh["scaler_mean"])) / np.asarray(head_hh["scaler_scale"])
    logits = np.asarray(head_hh["coef"]) @ zz + np.asarray(head_hh["intercept"])
    e = np.exp(logits - logits.max())
    return {lb: float(e[i] / e.sum()) for i, lb in enumerate(LABELS)}


comp_pool = [r for r in pool_rows if r["condition"] == "complete"
             and f"{r['dataset']}|{r['id']}" in hidden_train]
print(f"  complete pool rows with hidden: {len(comp_pool)}")
best3 = None
for wl in np.arange(0, 1.001, 0.1):
    for wq in np.arange(0, 1.001 - wl, 0.1):
        wh = 1 - wl - wq
        y, p = [], []
        for r in comp_pool:
            uid = f"{r['dataset']}|{r['id']}"
            hs = hh_scores(hidden_train[uid])
            sc = {lb: wl * r["plm"][lb] + wq * r["pq"][lb] + wh * hs[lb] for lb in LABELS}
            y.append(LABELS.index(r["truth"]))
            p.append(label_of(sc))
        m = macro_f1(y, p)
        if best3 is None or m > best3[0]:
            best3 = (m, round(wl, 2), round(wq, 2), round(wh, 2))
print(f"  best weights LM={best3[1]} Qwen={best3[2]} HH={best3[3]}  OOF MF1={best3[0]:.4f}")

# ================================================================== test evaluation
print("\n=== TEST (400 rows), designs frozen from OOF selection ===")


def alpha_pred(r, a_map=None, a_global=None):
    a = a_map[r["condition"]] if a_map else a_global
    sc = {lb: a * r["plm"][lb] + (1 - a) * r["pq"][lb] for lb in LABELS}
    return (LABELS.index(r["truth"]), label_of(sc))


def block_pred(r):
    p = predict_profile(r["features"], block_heads[r["condition"]])
    return (LABELS.index(r["truth"]), p if p is not None else 1)


def three_pred(r):
    uid = f"{r['dataset']}|{r['id']}"
    if r["condition"] != "complete" or uid not in hidden_test:
        return alpha_pred(r, a_map=alpha_cond)
    hs = hh_scores(hidden_test[uid])
    sc = {lb: best3[1] * r["plm"][lb] + best3[2] * r["pq"][lb] + best3[3] * hs[lb] for lb in LABELS}
    return (LABELS.index(r["truth"]), label_of(sc))


def fixed_pred(kind):
    def f(r):
        if kind == "LM":
            sc = r["plm"]
        elif kind == "Qwen":
            sc = r["pq"]
        else:
            sc = {lb: 0.5 * r["plm"][lb] + 0.5 * r["pq"][lb] for lb in LABELS}
        return (LABELS.index(r["truth"]), label_of(sc))
    return f


designs = {
    "LM only": fixed_pred("LM"),
    "Qwen only": fixed_pred("Qwen"),
    "E0 (a=0.50 everywhere)": fixed_pred("E0"),
    "A per-condition a": lambda r: alpha_pred(r, a_map=alpha_cond),
    "A' global a": lambda r: alpha_pred(r, a_global=alpha_global),
    "B per-condition head": block_pred,
    "C 3-expert (complete)": three_pred,
}
table = {}
for name, fn in designs.items():
    table[name] = summarize(per_cond(test_rows, fn))

print(f"\n{'design':<26} " + " ".join(f"{c[:8]:>8}" for c in CONDS) + f" {'mean':>8}")
print("-" * 76)
for name in designs:
    row = " ".join(f"{table[name][c]['mf1']:>8.4f}" for c in CONDS)
    print(f"{name:<26} {row} {table[name]['mean']['mf1']:>8.4f}")

print(f"\n{'design':<26} " + " ".join(f"{c[:8]:>8}" for c in CONDS) + f" {'mean':>8}  (accuracy)")
print("-" * 76)
for name in designs:
    row = " ".join(f"{table[name][c]['acc']:>8.4f}" for c in CONDS)
    print(f"{name:<26} {row} {table[name]['mean']['acc']:>8.4f}")

e0_pairs = [(LABELS.index(r["truth"]), label_of({lb: 0.5*r["plm"][lb]+0.5*r["pq"][lb] for lb in LABELS}))
            for r in test_rows]
print("\n=== McNemar vs E0 (400 rows) ===")
for name, fn in designs.items():
    if name.startswith("E0"):
        continue
    pairs = [fn(r) for r in test_rows]
    r = mcnemar(pairs, e0_pairs)
    print(f"  {name:<26} p={r['p']:.4f} (design+{r['first_only']}/E0+{r['second_only']})")

out = {
    "selection": {"alpha_per_condition": alpha_cond, "alpha_global": alpha_global,
                  "three_expert": {"LM": best3[1], "Qwen": best3[2], "HH": best3[3],
                                   "oof_mf1": best3[0]},
                  "block_heads": block_scores,
                  "oof_curves": {c: {str(a): round(v, 4) for a, v in zip(ALPHAS, curves[c])}
                                 for c in CONDS}},
    "test": table,
}
p = ROOT / "docs/results/best-fusion-design.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {p}")
