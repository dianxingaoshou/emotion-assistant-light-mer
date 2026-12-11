"""Verify the hidden-state head on the two places it was previously unverified.

1. Source-clean test subset (55 clips) — frozen head, no refit.
2. Source-grouped out-of-fold on the clips that already have hidden states, compared
   head-to-head with the LM head and E0 on exactly the same clips.

The hidden state is one vector per clip (extracted on complete media), so its four
condition columns are identical by construction; per-clip metrics are therefore the
same as metrics over the four replicated conditions.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_verify_hidden_head.py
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
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
SEED = 20261211
K = 5


def load_jsonl(name):
    return [json.loads(l) for l in (STUDY / name).open(encoding="utf-8-sig") if l.strip()]


def load_npz(name):
    z = np.load(HH / name, allow_pickle=True)
    return ({u: h.astype(np.float64) for u, h in zip(z["ids"].tolist(), z["hidden"])},
            {u: int(l) for u, l in zip(z["ids"].tolist(), z["labels"].tolist())})


def metrics(pairs):
    tot = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1 = [2 * corr[i] / (tot[i] + prop[i]) if tot[i] + prop[i] else 0.0 for i in range(3)]
    return {"n": len(pairs), "acc": sum(corr.values()) / len(pairs),
            "macro_f1": sum(f1) / 3}


def fit_hidden(X, y, folds=None, C_value=None):
    """Fit scaler+logreg; returns predict function."""
    scaler = StandardScaler().fit(X)
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=C_value or 0.01, solver="lbfgs", max_iter=3000, tol=1e-7)
        clf.fit(scaler.transform(X), y)
    return lambda Z: clf.predict(scaler.transform(Z))


def select_C(X, y, groups):
    """Pick C by source-grouped CV inside the given pool."""
    best = None
    uniq = sorted(set(groups))
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(uniq))
    fold = {uniq[i]: int(order[i]) % K for i in range(len(uniq))}
    for c in C_VALUES:
        preds = np.empty(len(y), dtype=int)
        for f in range(K):
            tr = np.array([fold[g] != f for g in groups])
            te = ~tr
            if tr.sum() < 10 or te.sum() == 0:
                continue
            pred = fit_hidden(X[tr], y[tr], C_value=c)
            preds[te] = pred(X[te])
        m = metrics(list(zip(y.tolist(), preds.tolist())))
        if best is None or m["macro_f1"] > best[0]:
            best = (m["macro_f1"], c)
    return best[1], best[0]


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "first_only": 0, "second_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(C(n, i) for i in range(k + 1)) / 2 ** n)),
            "first_only": b01, "second_only": b10}


def scores_to_label(scores):
    return max(scores, key=scores.get)


# ------------------------------------------------------------------ pools
test_rows = load_jsonl("test-expanded-features-full.jsonl")
dev_rows = load_jsonl("dev-features.jsonl")
orig_rows = load_jsonl("train-features.jsonl")
extra_rows = load_jsonl("train-extra-features.jsonl")

test_src = {(r["dataset"], r["source"]) for r in test_rows}
dev_src = {(r["dataset"], r["source"]) for r in dev_rows}
orig_src = {(r["dataset"], r["source"]) for r in orig_rows}
extra_src = {(r["dataset"], r["source"]) for r in extra_rows}

# hidden caches — prefer the full 412-clip extraction when present
full_cache = HH / "qwen-hidden-train-full.npz"
if full_cache.exists():
    hidden_a, lab_a = load_npz("qwen-hidden-train-full.npz")
    hidden_b, lab_b = {}, {}
    print(f"using full cache: {len(hidden_a)} clips")
else:
    hidden_a, lab_a = load_npz("qwen-hidden-train.npz")          # 156 (HH-v1 training set)
    hidden_b, lab_b = load_npz("qwen-hidden-train-extra.npz")    # 100
hidden_test, lab_test = load_npz("qwen-hidden-test-expanded.npz")
hidden_all = {**hidden_a, **hidden_b}

# OOF training pool (same definition as the LM/gate experiments)
pool_clips = [r for r in orig_rows
              if (r["dataset"], r["source"]) not in test_src
              and (r["dataset"], r["source"]) not in dev_src]
pool_ids = {f"{r['dataset']}|{r['id']}" for r in pool_clips}
pool_src = {f"{r['dataset']}|{r['id']}": (r["dataset"], r["source"]) for r in pool_clips}
pool_truth = {f"{r['dataset']}|{r['id']}": r["truth"] for r in pool_clips}

print(f"OOF pool: {len(pool_ids)} clips | with hidden: {len(pool_ids & set(hidden_all))}")

# ------------------------------------------------------------------ 1. clean test subset
clean_ids = {f"{r['dataset']}|{r['id']}" for r in test_rows
             if (r["dataset"], r["source"]) not in orig_src
             and (r["dataset"], r["source"]) not in dev_src
             and (r["dataset"], r["source"]) not in extra_src}
clean_uids = sorted(clean_ids & set(hidden_test))
print(f"clean test clips: {len(clean_ids)} | with hidden: {len(clean_uids)}")

head_v1 = json.loads((HH / "qwen-hidden-head.json").read_text(encoding="utf-8"))
head_v2 = json.loads((HH / "qwen-hidden-head-v2.json").read_text(encoding="utf-8"))


def predict_hh(vec, head):
    z = (vec - np.asarray(head["scaler_mean"])) / np.asarray(head["scaler_scale"])
    logits = np.asarray(head["coef"]) @ z + np.asarray(head["intercept"])
    e = np.exp(logits - logits.max())
    return {lb: float(e[i] / e.sum()) for i, lb in enumerate(LABELS)}


TRUTH_IDX = {lb: i for i, lb in enumerate(LABELS)}
clean_pairs = defaultdict(lambda: defaultdict(list))
for uid in clean_uids:
    ds = uid.split("|")[0]
    y = lab_test[uid]
    for name, head in (("HH-v1", head_v1), ("HH-v2", head_v2)):
        clean_pairs[name][ds].append((y, TRUTH_IDX[scores_to_label(predict_hh(hidden_test[uid], head))]))

print("\n=== source-clean test subset (55 clips) ===")
print(f"{'system':<12} {'chsims':>9} {'cmma':>9} {'overall':>9}   (Macro-F1)")
clean_means = {}
for name in ("HH-v1", "HH-v2"):
    per = clean_pairs[name]
    allp = [p for ds in per for p in per[ds]]
    m = metrics(allp)
    mc = metrics(per["chsims"]) if per["chsims"] else {"macro_f1": float("nan")}
    mm = metrics(per["cmma"]) if per["cmma"] else {"macro_f1": float("nan")}
    clean_means[name] = {"chsims": mc["macro_f1"], "cmma": mm["macro_f1"],
                         "all": m["macro_f1"], "acc": m["acc"]}
    print(f"{name:<12} {mc['macro_f1']:>9.4f} {mm['macro_f1']:>9.4f} {m['macro_f1']:>9.4f}")

# ------------------------------------------------------------------ 2. source-grouped OOF
avail = sorted(pool_ids & set(hidden_all))
print(f"\n=== source-grouped OOF on clips with cached hidden states ({len(avail)} clips) ===")
X = np.stack([hidden_all[u] for u in avail])
y = np.array([lab_a.get(u, lab_b.get(u)) for u in avail])
# group by source video (dataset + source), not by dataset name — there are only two
# datasets but many sources, and splitting on the dataset would leave folds empty.
groups = [f"{pool_src[u][0]}|{pool_src[u][1]}" for u in avail]
print(f"distinct source groups: {len(set(groups))}")

best_C, cv_mf1 = select_C(X, y, groups)
print(f"hidden head: C={best_C} (selected by source-grouped CV), cv Macro-F1={cv_mf1:.4f}")

uniq = sorted(set(groups))
rng = np.random.default_rng(SEED)
order = rng.permutation(len(uniq))
fold = {uniq[i]: int(order[i]) % K for i in range(len(uniq))}
pred_hh = np.empty(len(y), dtype=int)
for f in range(K):
    tr = np.array([fold[g] != f for g in groups])
    te = ~tr
    pred_hh[te] = fit_hidden(X[tr], y[tr], C_value=best_C)(X[te])

# LM and E0 on the same clips, from the cached OOF scores
oof_cache = STUDY / "oof-lm-scores.npz"
pred_lm, pred_e0, pred_q = {}, {}, {}
if oof_cache.exists():
    z = np.load(oof_cache, allow_pickle=True)
    oof = {tuple(k): v for k, v in zip(z["keys"].tolist(), z["scores"].tolist())}
    rows_by_clip = defaultdict(dict)
    for r in pool_clips:
        rows_by_clip[f"{r['dataset']}|{r['id']}"][r["condition"]] = r
    for uid in avail:
        ds, _, _ = uid.partition("|")
        # one prediction per clip using the complete condition
        row = rows_by_clip[uid].get("complete")
        if row is None:
            continue
        lm = oof.get((row["dataset"], row["id"], "complete"))
        raw = row.get("baseline", {}).get("scores")
        if lm is None or not raw:
            continue
        tot = sum(raw.values())
        q = {lb: raw.get(lb, 0.0) / tot for lb in LABELS}
        e0 = {lb: 0.5 * lm[lb] + 0.5 * q[lb] for lb in LABELS}
        pred_lm[uid] = TRUTH_IDX[scores_to_label(lm)]
        pred_q[uid] = TRUTH_IDX[scores_to_label(q)]
        pred_e0[uid] = TRUTH_IDX[scores_to_label(e0)]
elems = [(uid, int(y[i])) for i, uid in enumerate(avail) if uid in pred_lm]
print(f"clips comparable against LM/E0: {len(elems)}")

print("\n=== head-to-head on the same clips (Macro-F1) ===")
common = [uid for uid, _ in elems]
hh_pred = {uid: int(pred_hh[avail.index(uid)]) for uid in common}
systems = {
    "HH (OOF)": [hh_pred[u] for u in common],
    "LM (OOF)": [pred_lm[u] for u in common],
    "Qwen":     [pred_q[u] for u in common],
    "E0":       [pred_e0[u] for u in common],
}
truth = [t for _, t in elems]
print(f"{'system':<12} {'MF1':>8} {'acc':>8}")
res = {}
for name, preds in systems.items():
    m = metrics(list(zip(truth, preds)))
    res[name] = m
    print(f"{name:<12} {m['macro_f1']:>8.4f} {m['acc']:>8.4f}")

print("\n=== McNemar: HH (OOF) vs others ===")
for opp in ("LM (OOF)", "E0", "Qwen"):
    r = mcnemar(list(zip(truth, systems["HH (OOF)"])), list(zip(truth, systems[opp])))
    print(f"  vs {opp:<10} p={r['p']:.4f} (HH+{r['first_only']}/opp+{r['second_only']})")

out = {
    "clean_subset_55": clean_means,
    "oof_hidden": {"clips": len(avail), "C": best_C, "cv_macro_f1": cv_mf1,
                   "head_to_head": {k: v for k, v in res.items()},
                   "n_compared": len(common)},
}
p = ROOT / "docs/results/hidden-head-verification.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {p}")
