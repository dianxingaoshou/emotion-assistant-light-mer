"""Condition-matched evaluation of the hidden-state head on the no_text cell.

The training pool (train-expanded.jsonl) carries no transcripts, so every pooled hidden
state was produced from audio+video only. Test hidden states were originally extracted
with transcripts where available (40/100 clips), which made the train/test inputs
inconsistent. This script uses the audio+video-only test extraction so both sides see
the same modality set, and therefore evaluates only the no_text condition.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_eval_hidden_notext.py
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
IDX = {lb: i for i, lb in enumerate(LABELS)}
C_VALUES = (0.001, 0.01, 0.1, 1.0, 10.0)
SEED = 20261211
K = 5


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


def metrics(truth, pred):
    tot, prop = Counter(truth), Counter(pred)
    corr = Counter(t for t, p in zip(truth, pred) if t == p)
    f1 = [2 * corr[i] / (tot[i] + prop[i]) if tot[i] + prop[i] else 0.0 for i in range(3)]
    return {"n": len(truth), "mf1": sum(f1) / 3,
            "acc": sum(1 for t, p in zip(truth, pred) if t == p) / len(truth),
            "per_class": {LABELS[i]: (corr[i] / tot[i] if tot[i] else None) for i in range(3)}}


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "first_only": 0, "second_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(C(n, i) for i in range(k + 1)) / 2 ** n)),
            "first_only": b01, "second_only": b10}


def label_of(s):
    return IDX[max(s, key=s.get)]


# ------------------------------------------------------------------ data
test_rows = load_rows("test-expanded-features-full.jsonl")
dev_rows = load_rows("dev-features.jsonl")
orig_rows = load_rows("train-features.jsonl")
test_src = {(r["dataset"], r["source"]) for r in test_rows}
dev_src = {(r["dataset"], r["source"]) for r in dev_rows}
pool_rows = [r for r in orig_rows
             if (r["dataset"], r["source"]) not in test_src
             and (r["dataset"], r["source"]) not in dev_src]

tz = np.load(HH / "qwen-hidden-train-full.npz", allow_pickle=True)
hidden_pool = {u: h.astype(np.float64) for u, h in zip(tz["ids"].tolist(), tz["hidden"])}
new_test = HH / "qwen-hidden-test-no_text.npz"
old_test = HH / "qwen-hidden-test-expanded.npz"


def load_test_hidden(path):
    z = np.load(path, allow_pickle=True)
    return {u: h.astype(np.float64) for u, h in zip(z["ids"].tolist(), z["hidden"])}


hidden_new = load_test_hidden(new_test) if new_test.exists() else {}
hidden_old = load_test_hidden(old_test)

# pool clips with hidden states, complete condition rows carry the truth
pool_clips = {}
for r in pool_rows:
    uid = f"{r['dataset']}|{r['id']}"
    if uid in hidden_pool and uid not in pool_clips:
        pool_clips[uid] = (LABELS.index(r["truth"]), (r["dataset"], r["source"]))
print(f"pool clips with audio+video hidden states: {len(pool_clips)}")
print(f"test clips, condition-matched extraction : {len(hidden_new)}")
print(f"test clips, original mixed extraction    : {len(hidden_old)}")

# ------------------------------------------------------------------ train OOF on pool
uids = sorted(pool_clips)
X = np.stack([hidden_pool[u] for u in uids])
y = np.array([pool_clips[u][0] for u in uids])
groups = [pool_clips[u][1] for u in uids]
uniq = sorted(set(groups))
rng = np.random.default_rng(SEED)
order = rng.permutation(len(uniq))
fold = {uniq[i]: int(order[i]) % K for i in range(len(uniq))}


def fit_predict(Xtr, ytr, Xte, Cv):
    scaler = StandardScaler().fit(Xtr)
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=Cv, solver="lbfgs", max_iter=3000, tol=1e-7)
        clf.fit(scaler.transform(Xtr), ytr)
    return clf.predict(scaler.transform(Xte))


# choose C by the same grouped CV
bestC, best_m = None, None
for cv in C_VALUES:
    preds = np.empty(len(y), dtype=int)
    ok = True
    for f in range(K):
        tr = np.array([fold[g] != f for g in groups])
        te = ~tr
        if tr.sum() < 10 or te.sum() == 0:
            ok = False
            break
        preds[te] = fit_predict(X[tr], y[tr], X[te], cv)
    if not ok:
        continue
    m = metrics(y.tolist(), preds.tolist())["mf1"]
    print(f"  C={cv:<6} pool CV MF1={m:.4f}")
    if best_m is None or m > best_m:
        best_m, bestC = m, cv
print(f"selected C={bestC} (pool CV MF1={best_m:.4f})")

# ------------------------------------------------------------------ evaluate no_text
nt_rows = [r for r in test_rows if r["condition"] == "no_text"]
print(f"\nno_text test rows: {len(nt_rows)}")

systems = {}
for tag, hmap in (("HH (audio+video extract)", hidden_new),
                  ("HH (original mixed extract)", hidden_old)):
    if not hmap:
        continue
    rows = [r for r in nt_rows if f"{r['dataset']}|{r['id']}" in hmap]
    Xte = np.stack([hmap[f"{r['dataset']}|{r['id']}"] for r in rows])
    # fit on the whole pool, then predict the test cell
    scaler = StandardScaler().fit(X)
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=bestC, solver="lbfgs", max_iter=3000, tol=1e-7)
        clf.fit(scaler.transform(X), y)
    pred = clf.predict(scaler.transform(Xte)).tolist()
    systems[tag] = {"rows": rows, "pred": pred}

lm_pred, e0_pred, q_pred = [], [], []
for r in nt_rows:
    lm = predict_head(r["features"], DEPLOYED)["scores"]
    q = r["pq"]
    e0 = {lb: 0.5 * lm[lb] + 0.5 * q[lb] for lb in LABELS}
    lm_pred.append(label_of(lm))
    q_pred.append(label_of(q))
    e0_pred.append(label_of(e0))
truth = [IDX[r["truth"]] for r in nt_rows]
base = {"LM (deployed head)": lm_pred, "Qwen": q_pred, "E0 (0.5/0.5)": e0_pred}

print(f"\n=== no_text cell, all {len(nt_rows)} rows ===")
print(f"{'system':<30} {'MF1':>8} {'acc':>8}")
print("-" * 50)
res = {}
for name, v in base.items():
    m = metrics(truth, v)
    res[name] = {"mf1": m["mf1"], "acc": m["acc"], "pred": v, "n": m["n"]}
    print(f"{name:<30} {m['mf1']:>8.4f} {m['acc']:>8.4f}")

for name, v in systems.items():
    rows = v["rows"]
    keep = [i for i, r in enumerate(nt_rows) if r in rows]
    if len(keep) != len(nt_rows):
        # compare only on the rows this extraction covers
        sub_truth = [truth[i] for i in keep]
        others = {k: [p[i] for i in keep] for k, p in base.items()}
        m = metrics(sub_truth, v["pred"])
        res[name] = {"mf1": m["mf1"], "acc": m["acc"], "n": m["n"], "pred": v["pred"],
                     "rows_used": len(keep)}
        print(f"{name:<30} {m['mf1']:>8.4f} {m['acc']:>8.4f}   (n={len(keep)})")
        for k, p in others.items():
            mk = metrics(sub_truth, p)
            print(f"  {'- '+k:<28} {mk['mf1']:>8.4f} {mk['acc']:>8.4f}")
    else:
        m = metrics(truth, v["pred"])
        res[name] = {"mf1": m["mf1"], "acc": m["acc"], "pred": v["pred"], "n": m["n"]}
        print(f"{name:<30} {m['mf1']:>8.4f} {m['acc']:>8.4f}")

# compare the two extractions head to head on the rows both cover
if hidden_new and hidden_old:
    both = [i for i, r in enumerate(nt_rows)
            if f"{r['dataset']}|{r['id']}" in hidden_new and f"{r['dataset']}|{r['id']}" in hidden_old]
    if both:
        sub_truth = [truth[i] for i in both]
        scaler = StandardScaler().fit(X)
        with threadpool_limits(limits=2):
            clf = LogisticRegression(C=bestC, solver="lbfgs", max_iter=3000, tol=1e-7)
            clf.fit(scaler.transform(X), y)
        pn = clf.predict(scaler.transform(np.stack(
            [hidden_new[f"{nt_rows[i]['dataset']}|{nt_rows[i]['id']}"] for i in both]))).tolist()
        po = clf.predict(scaler.transform(np.stack(
            [hidden_old[f"{nt_rows[i]['dataset']}|{nt_rows[i]['id']}"] for i in both]))).tolist()
        mn, mo = metrics(sub_truth, pn), metrics(sub_truth, po)
        r = mcnemar(list(zip(sub_truth, pn)), list(zip(sub_truth, po)))
        print(f"\n=== extraction effect, same {len(both)} clips ===")
        print(f"  audio+video only : MF1 {mn['mf1']:.4f}  acc {mn['acc']:.4f}")
        print(f"  mixed (with text): MF1 {mo['mf1']:.4f}  acc {mo['acc']:.4f}")
        print(f"  McNemar p={r['p']:.4f} (a+v+{r['first_only']}/mixed+{r['second_only']})")
        res["extraction_effect"] = {"n": len(both), "audio_video_only": mn["mf1"],
                                    "mixed": mo["mf1"], "p": r["p"]}

out = {"C": bestC, "pool_cv_mf1": best_m, "no_text": res}
p = ROOT / "docs/results/hidden-notext-matched.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {p}")
