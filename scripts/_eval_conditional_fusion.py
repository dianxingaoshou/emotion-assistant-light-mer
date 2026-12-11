"""Conditional (evidence-gated) LM+Qwen fusion — corrected run.

Fixes over the first attempt
----------------------------
1. Baselines use the DEPLOYED head.json, not a head refit on the merged data.
2. `E0` is a true 50/50 average on all four conditions; `routing` (no_text -> LM)
   is a separate system, so the two are no longer identical by construction.
3. The gate is tuned on out-of-fold scores from the ORIGINAL training pool
   (train-features.jsonl, the data head.json was fit on), with sources that appear
   in the test set or dev excluded. Gate then applied unchanged to head.json scores.
4. Test is reported on all 400 rows AND on the 55 clips whose source appears in no
   training pool and not in dev.

Contamination note: train-features.jsonl shares 16 source videos with the test set,
train-extra-features.jsonl shares 20, dev shares 11 -> 45 of 64 chsims test clips
(32 unique clips after de-duplication by clip id) are not source-clean. Reported, not repaired.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe -I scripts/_eval_conditional_fusion.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
from math import comb as C
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS, HEAD_VERSION, predict_head

STUDY = T.STUDY
DEPLOYED = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
CONDS = ("complete", "no_audio", "no_text", "no_visual")
BLOCKS = ("audio", "visual", "text", "fused")
SEED = 20261211


def load_rows(path):
    rows, seen = [], set()
    for line in Path(path).open(encoding="utf-8-sig"):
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


def fit_profile(rows, blocks=BLOCKS):
    stats = T.train_statistics(rows)
    blocks = tuple(b for b in blocks if b in stats)
    idx, X = T.design(rows, blocks, stats)
    anchors = T.complete_targets(rows)
    x, y, w, _, _ = T.training_batch(X, idx, rows, anchors, 0.0)
    with threadpool_limits(limits=2):
        clf = LogisticRegression(C=0.002, solver="lbfgs", max_iter=3000, tol=1e-7)
        clf.fit(x, y, sample_weight=w)
    return {"version": HEAD_VERSION, "labels": list(LABELS), "blocks": list(blocks),
            "statistics": {b: stats[b] for b in blocks},
            "coefficients": clf.coef_.tolist(), "intercepts": clf.intercept_.tolist()}


def oof_scores(rows, k=5):
    groups = sorted({(r["dataset"], r["source"]) for r in rows})
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(groups))
    fold_of = {groups[i]: int(order[i]) % k for i in range(len(groups))}
    out = {}
    for f in range(k):
        hold = [r for r in rows if fold_of[(r["dataset"], r["source"])] == f]
        tr = [r for r in rows if fold_of[(r["dataset"], r["source"])] != f]
        prof = fit_profile(tr)
        for r in hold:
            out[(r["dataset"], r["id"], r["condition"])] = predict_head(r["features"], prof)["scores"]
    return out, fold_of


def block_support(features, profile):
    W = np.asarray(profile["coefficients"])
    stats, blocks, off = profile["statistics"], profile["blocks"], 0
    contrib = {}
    for b in blocks:
        dim = len(stats[b]["mean"])
        vec = features.get(b)
        if vec is None:
            contrib[b] = np.zeros(len(LABELS))
        else:
            mean, scale = np.asarray(stats[b]["mean"]), np.asarray(stats[b]["scale"])
            contrib[b] = W[:, off:off + dim] @ ((np.asarray(vec, dtype=np.float64) - mean) / scale)
        off += dim + 1
    return contrib


def label_of(s):
    return max(s, key=s.get)


def conf(s):
    return max(s.values())


def margin(s):
    v = sorted(s.values(), reverse=True)
    return v[0] - v[1]


# ---------------------------------------------------------------- gates
def g_agree(lm, q, sup, delta):
    if label_of(lm) == label_of(q):
        return lm if conf(lm) >= conf(q) else q
    return q if conf(q) > conf(lm) + delta else lm


def g_tau(lm, q, sup, tau):
    if label_of(lm) == label_of(q):
        return lm if conf(lm) >= conf(q) else q
    return q if conf(q) >= tau else lm


def g_kappa(lm, q, sup, kappa):
    w = 1.0 / (1.0 + np.exp(-kappa * (conf(q) - conf(lm))))
    return {lb: (1 - w) * lm[lb] + w * q[lb] for lb in LABELS}


def g_corr(lm, q, sup, need):
    if label_of(lm) == label_of(q):
        return lm if conf(lm) >= conf(q) else q
    target = label_of(q)
    votes = sum(1 for blk, c in sup.items() if len(c) and LABELS[int(np.argmax(c))] == target)
    return q if votes >= need else lm


def g_margin(lm, q, sup, m):
    if margin(lm) >= m:
        return lm
    return {lb: 0.5 * lm[lb] + 0.5 * q[lb] for lb in LABELS}


GATES = {
    "agree":       (g_agree,  [-0.10, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]),
    "tau":         (g_tau,    [0.34, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90]),
    "kappa":       (g_kappa,  [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64]),
    "corroborate": (g_corr,   [1, 2, 3, 4]),
    "margin":      (g_margin, [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60]),
}


# ---------------------------------------------------------------- metrics
def metrics(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1   = [2 * corr[lb] / (tot[lb] + prop[lb]) if tot[lb] + prop[lb] else 0.0 for lb in LABELS]
    return {"n": len(pairs), "acc": sum(corr.values()) / len(pairs),
            "macro_f1": sum(f1) / len(LABELS)}


def mcnemar(a, b):
    b01 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 == t and p2 != t)
    b10 = sum(1 for (t, p1), (_, p2) in zip(a, b) if p1 != t and p2 == t)
    n = b01 + b10
    if n == 0:
        return {"p": 1.0, "first_only": 0, "second_only": 0}
    k = min(b01, b10)
    return {"p": float(min(1.0, 2 * sum(C(n, i) for i in range(k + 1)) / 2 ** n)),
            "first_only": b01, "second_only": b10}


def run(rows, scorer):
    per = defaultdict(list)
    for r in rows:
        per[f"{r['dataset']}/{r['condition']}"].append((r["truth"], label_of(scorer(r))))
    return per


def summarise(per):
    cells = [f"{ds}/{c}" for ds in ("chsims", "cmma") for c in CONDS]
    m = {c: metrics(per[c]) for c in cells}
    means = {ds: {k: float(np.mean([m[f"{ds}/{c}"][k] for c in CONDS]))
                  for k in ("acc", "macro_f1")} for ds in ("chsims", "cmma")}
    means["all"] = {k: float(np.mean([m[c][k] for c in cells])) for k in ("acc", "macro_f1")}
    return m, means


# ---------------------------------------------------------------- pools
test_rows  = load_rows(STUDY / "test-expanded-features-full.jsonl")
dev_rows   = load_rows(STUDY / "dev-features.jsonl")
orig_rows  = load_rows(STUDY / "train-features.jsonl")

test_src = {(r["dataset"], r["source"]) for r in test_rows}
dev_src  = {(r["dataset"], r["source"]) for r in dev_rows}
orig_src = {(r["dataset"], r["source"]) for r in orig_rows}
extra_src = {(r["dataset"], r["source"]) for r in load_rows(STUDY / "train-extra-features.jsonl")}

tune_rows = [r for r in orig_rows
             if (r["dataset"], r["source"]) not in test_src
             and (r["dataset"], r["source"]) not in dev_src]
tune_src = {(r["dataset"], r["source"]) for r in tune_rows}

clean_clips = {(r["dataset"], r["id"]) for r in test_rows
               if (r["dataset"], r["source"]) not in orig_src
               and (r["dataset"], r["source"]) not in dev_src
               and (r["dataset"], r["source"]) not in extra_src}
n_clips = len({(r["dataset"], r["id"]) for r in test_rows})

print(f"tuning pool : {len(tune_rows)} rows / {len(tune_src)} sources "
      f"(train-features.jsonl minus test and dev sources)")
print(f"dev pool    : {len(dev_rows)} rows")
print(f"test pool   : {len(test_rows)} rows / {n_clips} clips")
print(f"source-clean test clips: {len(clean_clips)} / {n_clips} "
      f"(chsims {sum(1 for d, _ in clean_clips if d == 'chsims')}, "
      f"cmma {sum(1 for d, _ in clean_clips if d == 'cmma')})")

print("\nfitting out-of-fold LM scores on the tuning pool ...", flush=True)
oof, folds = oof_scores(tune_rows)
for r in tune_rows:
    r["plm"] = oof[(r["dataset"], r["id"], r["condition"])]
    r["sup"] = block_support(r["features"], DEPLOYED)
for r in dev_rows + test_rows:
    r["plm"] = predict_head(r["features"], DEPLOYED)["scores"]
    r["sup"] = block_support(r["features"], DEPLOYED)

# ---------------------------------------------------------------- scorers
def sc_lm(r):
    return r["plm"]


def sc_qwen(r):
    return r["pq"] if r["pq"] is not None else r["plm"]


def sc_e0(r):
    q = r["pq"]
    return r["plm"] if q is None else {lb: 0.5 * r["plm"][lb] + 0.5 * q[lb] for lb in LABELS}


def sc_routing(r):
    return r["plm"] if r["condition"] == "no_text" or r["pq"] is None else sc_e0(r)


def make_gate(fn, p):
    def f(r):
        if r["condition"] == "no_text" or r["pq"] is None:
            return r["plm"]
        return fn(r["plm"], r["pq"], r["sup"], p)
    return f


BASE = {"LM-only": sc_lm, "Qwen-only": sc_qwen, "E0 (50/50 all cond.)": sc_e0,
        "routing (no_text->LM)": sc_routing}

# ---------------------------------------------------------------- tune
print("\n=== gate sweep on out-of-fold tuning pool (criterion: mean Macro-F1 over 8 cells) ===")
print(f"{'gate':<12} {'param':>7} {'oof MF1':>9} {'oof acc':>8}")
print("-" * 40)
sweep, ranked = {}, []
for gname, (fn, grid) in GATES.items():
    for p in grid:
        per = run(tune_rows, make_gate(fn, p))
        _, means = summarise(per)
        sweep[f"{gname}:{p}"] = means["all"]["macro_f1"]
        ranked.append((means["all"]["macro_f1"], gname, p))
        print(f"{gname:<12} {p:>7} {means['all']['macro_f1']:>9.4f} {means['all']['acc']:>8.4f}")
ranked.sort(reverse=True)
print("-" * 40)
g_best, p_best = ranked[0][1], ranked[0][2]
print(f"selected: {g_best} (param={p_best}, oof MF1={ranked[0][0]:.4f})")
print("top 3:", [(g, p, round(v, 4)) for v, g, p in ranked[:3]])

SYS = dict(BASE)
SYS[f"gated:{g_best}"] = make_gate(GATES[g_best][0], p_best)

# ---------------------------------------------------------------- evaluate
cells_m, means, pooled, clean_m, clean_means, clean_pooled = {}, {}, {}, {}, {}, {}
clean_rows = [r for r in test_rows if (r["dataset"], r["id"]) in clean_clips]
for name, sc in SYS.items():
    per = run(test_rows, sc)
    cells_m[name], means[name] = summarise(per)
    pooled[name] = [p for c in per for p in per[c]]
    per_c = run(clean_rows, sc)
    clean_m[name], clean_means[name] = summarise(per_c)
    clean_pooled[name] = [p for c in per_c for p in per_c[c]]

hdr = ["system"] + [f"{ds[:3]}/{c[:6]}" for ds in ("chsims", "cmma") for c in CONDS] + \
      ["chsims", "cmma", "overall"]
for metric, label in (("macro_f1", "TEST full 400 rows — Macro-F1"),
                      ("acc", "TEST full 400 rows — Accuracy")):
    print(f"\n=== {label} ===")
    print(" | ".join(f"{h:<15}" for h in hdr))
    print("-" * 135)
    for name in SYS:
        vals = [f"{cells_m[name][f'{ds}/{c}'][metric]:.3f}" for ds in ("chsims", "cmma") for c in CONDS]
        vals += [f"{means[name][ds][metric]:.3f}" for ds in ("chsims", "cmma")]
        vals.append(f"{means[name]['all'][metric]:.3f}")
        print(" | ".join([f"{name:<15}"] + [f"{v:>15}" for v in vals]))

gname = f"gated:{g_best}"
print(f"\n=== source-clean subset ({len(clean_clips)} clips x 4 cond) — Macro-F1 ===")
for name in SYS:
    print(f"  {name:<26} chsims {clean_means[name]['chsims']['macro_f1']:.4f}  "
          f"cmma {clean_means[name]['cmma']['macro_f1']:.4f}  "
          f"overall {clean_means[name]['all']['macro_f1']:.4f}")

print(f"\n=== McNemar: {gname} vs baselines ===")
mcn = {}
for opp in BASE:
    full = mcnemar(pooled[gname], pooled[opp])
    cle  = mcnemar(clean_pooled[gname], clean_pooled[opp])
    mcn[opp] = {"full": full, "clean": cle}
    print(f"  vs {opp:<26} full p={full['p']:.4f} (gate+{full['first_only']}/opp+{full['second_only']})"
          f"   clean p={cle['p']:.4f} (gate+{cle['first_only']}/opp+{cle['second_only']})")

out = {
    "protocol": {
        "baseline_head": "head.json (deployed, trained on train-features.jsonl)",
        "tuning_pool": f"{len(tune_rows)} rows / {len(tune_src)} sources, 5-fold source-grouped OOF",
        "dev_pool": f"{len(dev_rows)} rows, scored by head.json",
        "test_pool": f"{len(test_rows)} rows, gate frozen",
        "source_clean_test": f"{len(clean_clips)} of {n_clips} clips",
        "contamination": ("train-features.jsonl shares 16 source videos with test, "
                          "train-extra-features.jsonl 20, dev 11; 45 of 64 chsims test clips affected"),
        "selection": "mean Macro-F1 over 8 dataset-condition cells on the OOF tuning pool",
        "gates_act_on": "complete / no_audio / no_visual (no_text -> LM)",
    },
    "selected": {"gate": g_best, "param": p_best, "oof_macro_f1": ranked[0][0]},
    "sweep": sweep,
    "test_cells": cells_m,
    "test_means": means,
    "clean_cells": clean_m,
    "clean_means": clean_means,
    "mcnemar": mcn,
}
p = ROOT / "docs/results/conditional-fusion-gate.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {p}")
