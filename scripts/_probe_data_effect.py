"""Controlled probe: isolate the DATA effect from the ARCHITECTURE effect for head-v2.

A: merged-clean data + architecture forced to `all` (4 blocks, same as head.json)
B: original train data + architecture forced to `all`   (reproduces head.json, sanity check)
C: merged-clean data + unimodal (3 blocks)               (reproduces head-v2, sanity check)

If A collapses on chsims like C, the data merge is the cause.
If A holds up like B, the architecture switch was the cause.
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS, predict_head

STUDY = T.STUDY
CONDS = ("complete", "no_audio", "no_text", "no_visual")


def fit_fixed(train, dev, blocks, consistency_grid=(0.0, 0.2)):
    statistics = T.train_statistics(train)
    blocks = tuple(b for b in blocks if b in statistics)
    anchors = T.complete_targets(train)
    tr_idx, x_tr = T.design(train, blocks, statistics)
    dv_idx, x_dv = T.design(dev, blocks, statistics)
    best = None
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        for cw in consistency_grid:
            xb, yb, wb, _, _ = T.training_batch(x_tr, tr_idx, train, anchors, cw)
            for strength in T.C_VALUES:
                clf = LogisticRegression(C=strength, solver="lbfgs", max_iter=3000, tol=1e-7)
                clf.fit(xb, yb, sample_weight=wb)
                preds = [None] * len(dev)
                for i, p in zip(dv_idx, clf.predict(x_dv).tolist(), strict=True):
                    preds[i] = p
                m = T._metrics(dev, preds)
                key = (m["cell_mean"]["macro_f1"], -strength)
                if best is None or key > best[0]:
                    best = (key, {"version": T.HEAD_VERSION, "model_sha256": T.STAGE_SHA256,
                                  "labels": list(LABELS), "blocks": list(blocks),
                                  "statistics": {b: statistics[b] for b in blocks},
                                  "coefficients": clf.coef_.tolist(),
                                  "intercepts": clf.intercept_.tolist(),
                                  "input_dimension": xb.shape[1]},
                             strength, cw, m["cell_mean"]["macro_f1"])
    return best[1], best[2], best[3], best[4]


def load_test():
    rows, seen = [], set()
    for line in (STUDY / "test-expanded-features-full.jsonl").open(encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["dataset"], r["id"], r["condition"])
        if k in seen or r["condition"] not in CONDS or r["truth"] not in LABELS:
            continue
        seen.add(k)
        feats = r.get("baseline", {}).get("head_features") or {}
        r["features"] = {fk: np.asarray(fv, dtype=np.float64) for fk, fv in feats.items()}
        rows.append(r)
    return rows


def mt(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1   = [2*corr[lb]/(tot[lb]+prop[lb]) if tot[lb]+prop[lb] else 0.0 for lb in LABELS]
    return {"accuracy": sum(corr.values())/len(pairs), "macro_f1": sum(f1)/len(LABELS)}


def evaluate(profile, rows):
    per = defaultdict(list)
    for r in rows:
        sc = predict_head(r["features"], profile).get("scores")
        if not sc:
            continue
        per[f"{r['dataset']}/{r['condition']}"].append((r["truth"], max(sc, key=sc.get)))
    out = {}
    for ds in ("chsims", "cmma"):
        cells = [mt(per[f"{ds}/{c}"]) for c in CONDS]
        out[ds] = {
            "acc": sum(c["accuracy"] for c in cells) / 4,
            "mf1": sum(c["macro_f1"] for c in cells) / 4,
            "per_cond_mf1": {c: round(mt(per[f"{ds}/{c}"])["macro_f1"], 4) for c in CONDS},
        }
    return out


dev = T.load_split(STUDY / "dev-features.jsonl")
rows = load_test()

variants = {
    "A  merged数据 + all架构": ("train-merged-clean.jsonl", ("audio", "visual", "text", "fused")),
    "B  原始数据   + all架构": ("train-for-isolation-ORIG.jsonl", ("audio", "visual", "text", "fused")),
    "C  merged数据 + unimodal": ("train-merged-clean.jsonl", ("audio", "visual", "text")),
}

# materialise the original training subset for B
orig = []
seen = set()
for line in (STUDY / "train-features.jsonl").open(encoding="utf-8-sig"):
    if not line.strip():
        continue
    r = json.loads(line)
    k = (r["dataset"], r["id"], r["condition"])
    if k in seen:
        continue
    seen.add(k)
    orig.append(r)
(STUDY / "train-for-isolation-ORIG.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in orig) + "\n", encoding="utf-8")

print(f"{'variant':<26} {'C':>6} {'cw':>4} {'devMF1':>7} | {'chsims mf1':>10} {'cmma mf1':>9} "
      f"| {'chsims acc':>10} {'cmma acc':>9}")
print("-" * 100)
results = {}
for name, (fname, blocks) in variants.items():
    train = T.load_split(STUDY / fname)
    prof, C, cw, dev_mf1 = fit_fixed(train, dev, blocks)
    ev = evaluate(prof, rows)
    results[name] = {"train_file": fname, "blocks": list(blocks), "C": C,
                     "consistency_weight": cw, "dev_cell_mean_macro_f1": dev_mf1,
                     "test": ev,
                     "train_rows": len(train),
                     "train_clips": len({(r["dataset"], r["id"]) for r in train})}
    print(f"{name:<26} {C:>6} {cw:>4} {dev_mf1:>7.4f} | {ev['chsims']['mf1']:>10.4f} "
          f"{ev['cmma']['mf1']:>9.4f} | {ev['chsims']['acc']:>10.4f} {ev['cmma']['acc']:>9.4f}")
    print(f"{'':<26} chsims per-cond: {ev['chsims']['per_cond_mf1']}")
    print(f"{'':<26} cmma  per-cond: {ev['cmma']['per_cond_mf1']}")

out = ROOT / "docs/results/fusion-data-vs-architecture.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"\nSaved: {out}")
