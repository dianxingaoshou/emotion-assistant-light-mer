"""Consolidated comparison: every algorithm x every input condition on the 400-row expanded test set.

One table, accuracy and Macro-F1 per cell + pooled means.

Run from project root:
    .runtime/chsims-teacher/venv/Scripts/python.exe -I scripts/_compare_all_systems.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

ROOT  = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
HH    = STUDY / "qwen-hidden-head-study"
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

from emotion_assistant.light_mer_head import LABELS, design_vector, predict_head

LABEL_TO_IDX = {lb: i for i, lb in enumerate(LABELS)}
CONDS = ("complete", "no_audio", "no_text", "no_visual")
DATASETS = ("chsims", "cmma")

# ---------------------------------------------------------------- heads
head_orig  = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
head_v2    = json.loads((STUDY / "head-v2.json").read_text(encoding="utf-8"))
head_proto = json.loads((STUDY / "proto-head-study/proto-head.json").read_text(encoding="utf-8"))
hh_v1      = json.loads((HH / "qwen-hidden-head.json").read_text(encoding="utf-8"))
hh_v2      = json.loads((HH / "qwen-hidden-head-v2.json").read_text(encoding="utf-8"))

npz = np.load(HH / "qwen-hidden-test-expanded.npz", allow_pickle=True)
hidden_map = {uid: h.astype(np.float64) for uid, h in zip(npz["ids"].tolist(), npz["hidden"])}


# ---------------------------------------------------------------- predictors
def pca_transform(vec, pca):
    return np.asarray(pca["components"]) @ vec


def proto_features(features, blocks, statistics, pca, prototypes):
    fused = features.get("fused")
    if fused is None or "fused" not in statistics:
        return [0.0, 0.0, 0.0]
    center = np.asarray(statistics["fused"]["mean"])
    scale  = np.asarray(statistics["fused"]["scale"])
    normed = (np.asarray(fused, dtype=np.float64) - center) / scale
    reduced = pca_transform(normed, pca)
    return [0.0 if prototypes.get(lb) is None
            else float(np.linalg.norm(reduced - np.asarray(prototypes[lb])))
            for lb in LABELS]


def predict_proto(features, profile):
    blocks = tuple(profile["blocks"])
    if not features or not any(features.get(b) is not None for b in blocks):
        return None
    stats = profile["statistics"]
    vec   = design_vector(features, blocks, stats)
    logits = np.asarray(profile["coefficients"]) @ np.asarray(vec) + np.asarray(profile["intercepts"])
    pca      = profile.get("pca")
    pca_pros = {lb: np.asarray(v) for lb, v in profile.get("pca_prototypes", {}).items()}
    if pca and pca_pros:
        dists = np.asarray(proto_features(features, blocks, stats, pca, pca_pros))
        logits = logits + np.asarray(profile.get("proto_coef", [0.0]*3)) @ dists \
                 + float(profile.get("proto_bias", 0.0))
    logits = logits.copy()
    logits[LABEL_TO_IDX["neutral"]] -= float(profile.get("neutral_margin", 0.0))
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    return {lb: float(p[i]) for i, lb in enumerate(LABELS)}


def predict_hidden(vec, head):
    mean  = np.asarray(head["scaler_mean"])
    scale = np.asarray(head["scaler_scale"])
    z     = (vec - mean) / scale
    logits = np.asarray(head["coef"]) @ z + np.asarray(head["intercept"])
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    return {lb: float(p[i]) for i, lb in enumerate(LABELS)}


def entropy_fuse(sc1, sc2, alpha=3.0, nps=0.3):
    p1 = np.clip([sc1[lb] for lb in LABELS], 1e-12, 1); p1 /= p1.sum()
    p2 = np.clip([sc2[lb] for lb in LABELS], 1e-12, 1); p2 /= p2.sum()
    u1 = float(-np.dot(p1, np.log(p1)) / np.log(3))
    u2 = float(-np.dot(p2, np.log(p2)) / np.log(3))
    w1, w2 = (1-u1)**alpha, (1-u2)**alpha
    tot = w1 + w2
    comb = (w1*p1 + w2*p2)/tot if tot > 1e-12 else (p1+p2)/2
    fused = {lb: float(comb[i]) for i, lb in enumerate(LABELS)}
    fused["neutral"] = min(1.0, fused["neutral"] + nps*(1-fused["neutral"]))
    t = sum(fused.values())
    return {lb: v/t for lb, v in fused.items()}


def avg(s1, s2):
    return {lb: (s1[lb] + s2[lb])/2 for lb in LABELS}


def argmax(scores):
    return max(scores, key=scores.__getitem__)


# ---------------------------------------------------------------- metrics
def metrics(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    f1   = [2*corr[lb]/(tot[lb]+prop[lb]) if tot[lb]+prop[lb] else 0.0 for lb in LABELS]
    return {"acc": sum(corr.values())/len(pairs), "mf1": sum(f1)/len(LABELS)}


# ---------------------------------------------------------------- load rows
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
print(f"rows: {len(rows)}")

SYSTEMS = []


def add(name, fn):
    SYSTEMS.append((name, fn))


def sc_or_default(scores):
    return scores if scores else {lb: 1/3 for lb in LABELS}


add("Qwen-only (原模型)",  lambda r: sc_or_default(
        {lb: float(r["baseline"]["scores"].get(lb, 0)) /
             max(sum(r["baseline"]["scores"].values()), 1e-12)
         for lb in LABELS} if r["baseline"].get("scores") else None))
add("LM-orig (head.json)",  lambda r: sc_or_default(predict_head(r["features"], head_orig).get("scores")))
add("LM-proto",             lambda r: sc_or_default(predict_proto(r["features"], head_proto)))
add("LM-v2 (head-v2.json)", lambda r: sc_or_default(predict_head(r["features"], head_v2).get("scores")))
add("E0 = (LM-orig+Qwen)/2", lambda r: avg(sc_or_default(predict_head(r["features"], head_orig).get("scores")),
                                           sc_or_default({lb: float(r["baseline"]["scores"].get(lb,0)) /
                                                          max(sum(r["baseline"]["scores"].values()),1e-12)
                                                          for lb in LABELS} if r["baseline"].get("scores") else None)))
add("E0(v2) = (LM-v2+Qwen)/2", lambda r: avg(sc_or_default(predict_head(r["features"], head_v2).get("scores")),
                                             sc_or_default({lb: float(r["baseline"]["scores"].get(lb,0)) /
                                                            max(sum(r["baseline"]["scores"].values()),1e-12)
                                                            for lb in LABELS} if r["baseline"].get("scores") else None)))
add("E3 = 熵加权(LM-proto,Qwen)", lambda r: entropy_fuse(
        predict_proto(r["features"], head_proto) or {lb: 1/3 for lb in LABELS},
        {lb: float(r["baseline"]["scores"].get(lb,0)) /
             max(sum(r["baseline"]["scores"].values()),1e-12) for lb in LABELS} if r["baseline"].get("scores")
        else {lb: 1/3 for lb in LABELS}))


def hidden_scores(r, head):
    uid = f"{r['dataset']}|{r['id']}"
    if uid in hidden_map:
        return predict_hidden(hidden_map[uid], head)
    return None


add("HH-v1 单独 (隐状态头)", lambda r: sc_or_default(hidden_scores(r, hh_v1)))
add("HH-v2 单独 (隐状态头)", lambda r: sc_or_default(hidden_scores(r, hh_v2)))


def routing_orig(r):
    lm = sc_or_default(predict_head(r["features"], head_orig).get("scores"))
    if r["condition"] == "no_text":
        return lm
    q = sc_or_default({lb: float(r["baseline"]["scores"].get(lb,0)) /
                          max(sum(r["baseline"]["scores"].values()),1e-12)
                       for lb in LABELS} if r["baseline"].get("scores") else None)
    return avg(lm, q)


def routing_v2(r):
    lm = sc_or_default(predict_head(r["features"], head_v2).get("scores"))
    if r["condition"] == "no_text":
        return lm
    q = sc_or_default({lb: float(r["baseline"]["scores"].get(lb,0)) /
                          max(sum(r["baseline"]["scores"].values()),1e-12)
                       for lb in LABELS} if r["baseline"].get("scores") else None)
    return avg(lm, q)


def hh_route(r, head):
    lm = sc_or_default(predict_head(r["features"], head_v2).get("scores")) if head is hh_v2 \
         else sc_or_default(predict_head(r["features"], head_orig).get("scores"))
    if r["condition"] == "no_text":
        return lm
    hs = hidden_scores(r, head)
    return lm if hs is None else avg(lm, hs)


add("路由 (orig): no_text→LM, 其余→E0", routing_orig)
add("路由v2: no_text→LM-v2, 其余→E0(v2)", routing_v2)
add("HH-v1+路由", lambda r: hh_route(r, hh_v1))
add("HH-v2+路由", lambda r: hh_route(r, hh_v2))

# ---------------------------------------------------------------- evaluate
cells = [f"{ds}/{c}" for ds in DATASETS for c in CONDS]
table = {}
for name, fn in SYSTEMS:
    per = defaultdict(list)
    for r in rows:
        pred = argmax(fn(r))
        per[f"{r['dataset']}/{r['condition']}"].append((r["truth"], pred))
    table[name] = {cell: metrics(per[cell]) for cell in cells}

# means
for name in table:
    for ds in DATASETS:
        cs = [table[name][f"{ds}/{c}"] for c in CONDS]
        table[name][f"{ds}/mean"] = {k: sum(c[k] for c in cs)/len(cs) for k in ("acc", "mf1")}
    cs = [table[name][c] for c in cells]
    table[name]["all/mean"] = {k: sum(c[k] for c in cs)/len(cs) for k in ("acc", "mf1")}

# ---------------------------------------------------------------- print
hdr = ["系统"] + [f"{ds[:4]}/{c[:8]}" for ds in DATASETS for c in CONDS] + \
      ["chsims 均", "cmma 均", "总均"]
for metric, label in (("acc", "检测精度 (Accuracy)"), ("mf1", "Macro-F1")):
    print(f"\n### {label}\n")
    print(" | ".join(hdr))
    print(" | ".join(["-"*len(h) for h in hdr]))
    for name, _ in SYSTEMS:
        vals = [f"{table[name][c][metric]:.3f}" for c in cells]
        vals += [f"{table[name][f'{ds}/mean'][metric]:.3f}" for ds in DATASETS]
        vals.append(f"{table[name]['all/mean'][metric]:.3f}")
        print(" | ".join([name] + vals))

# ---------------------------------------------------------------- save
out = {
    "systems": [n for n, _ in SYSTEMS],
    "cells": cells,
    "metrics": table,
}
p = ROOT / "docs/results/algorithm-comparison.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved: {p}")
