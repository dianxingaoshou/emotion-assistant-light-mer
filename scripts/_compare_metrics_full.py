"""Full metric table: accuracy / macro precision / macro recall / macro-F1, each system
against Light-MER alone, on the 400-row expanded test set.

Reference = the deployed Light-MER linear head (head.json, "LM-orig").

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_compare_metrics_full.py
"""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
HH = STUDY / "qwen-hidden-head-study"
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

from emotion_assistant.light_mer_head import LABELS, design_vector, predict_head

IDX = {lb: i for i, lb in enumerate(LABELS)}
CONDS = ("complete", "no_audio", "no_text", "no_visual")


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


def full_metrics(gold, pred):
    n = len(gold)
    tp = Counter()
    pred_c = Counter(pred)
    gold_c = Counter(gold)
    for g, p in zip(gold, pred):
        if g == p:
            tp[g] += 1
    prec = [tp[i] / pred_c[i] if pred_c[i] else 0.0 for i in range(3)]
    rec = [tp[i] / gold_c[i] if gold_c[i] else 0.0 for i in range(3)]
    f1 = [2 * prec[i] * rec[i] / (prec[i] + rec[i]) if prec[i] + rec[i] else 0.0
          for i in range(3)]
    return {"acc": sum(tp.values()) / n,
            "precision": sum(prec) / 3,
            "recall": sum(rec) / 3,
            "macro_f1": sum(f1) / 3,
            "per_class": {LABELS[i]: {"p": prec[i], "r": rec[i], "f1": f1[i]}
                          for i in range(3)}}


def label_of(s):
    return IDX[max(s, key=s.get)]


# ------------------------------------------------------------------ heads
head_orig = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
head_v2 = json.loads((STUDY / "head-v2.json").read_text(encoding="utf-8"))
head_proto = json.loads((STUDY / "proto-head-study/proto-head.json").read_text(encoding="utf-8"))
hh1 = json.loads((HH / "qwen-hidden-head.json").read_text(encoding="utf-8"))
hh2 = json.loads((HH / "qwen-hidden-head-v2.json").read_text(encoding="utf-8"))


def predict_proto(features, profile):
    blocks = tuple(profile["blocks"])
    if not features or not any(features.get(b) is not None for b in blocks):
        return None
    stats = profile["statistics"]
    vec = np.asarray(design_vector(features, blocks, stats), dtype=np.float64)
    logits = np.asarray(profile["coefficients"]) @ vec + np.asarray(profile["intercepts"])
    pca = profile.get("pca")
    protos = {lb: np.asarray(v) for lb, v in profile.get("pca_prototypes", {}).items()}
    if pca and protos:
        center = np.asarray(stats["fused"]["mean"])
        scale = np.asarray(stats["fused"]["scale"])
        normed = (np.asarray(features["fused"], dtype=np.float64) - center) / scale
        red = np.asarray(pca["components"]) @ normed
        d = np.array([np.linalg.norm(red - protos[lb]) if protos.get(lb) is not None else 0.0
                      for lb in LABELS])
        logits = logits + np.asarray(profile.get("proto_coef", [0.0] * 3)) @ d \
                 + float(profile.get("proto_bias", 0.0))
    logits = logits.copy()
    logits[IDX["neutral"]] -= float(profile.get("neutral_margin", 0.0))
    e = np.exp(logits - logits.max())
    p = e / e.sum()
    return {lb: float(p[i]) for i, lb in enumerate(LABELS)}


def predict_hh(vec, head):
    z = (vec - np.asarray(head["scaler_mean"])) / np.asarray(head["scaler_scale"])
    logits = np.asarray(head["coef"]) @ z + np.asarray(head["intercept"])
    e = np.exp(logits - logits.max())
    return {lb: float(e[i] / e.sum()) for i, lb in enumerate(LABELS)}


hz = np.load(HH / "qwen-hidden-test-expanded.npz", allow_pickle=True)
hidden_mixed = {u: h.astype(np.float64) for u, h in zip(hz["ids"].tolist(), hz["hidden"])}
nz = HH / "qwen-hidden-test-no_text.npz"
hidden_av = {}
if nz.exists():
    z = np.load(nz, allow_pickle=True)
    hidden_av = {u: h.astype(np.float64) for u, h in zip(z["ids"].tolist(), z["hidden"])}


def avg(a, b):
    return {lb: (a[lb] + b[lb]) / 2 for lb in LABELS}


def entropy_fuse(s1, s2, alpha=3.0, nps=0.3):
    p1 = np.clip([s1[lb] for lb in LABELS], 1e-12, 1); p1 /= p1.sum()
    p2 = np.clip([s2[lb] for lb in LABELS], 1e-12, 1); p2 /= p2.sum()
    u1 = float(-np.dot(p1, np.log(p1)) / np.log(3))
    u2 = float(-np.dot(p2, np.log(p2)) / np.log(3))
    w1, w2 = (1 - u1) ** alpha, (1 - u2) ** alpha
    comb = (w1 * p1 + w2 * p2) / (w1 + w2)
    out = {lb: float(comb[i]) for i, lb in enumerate(LABELS)}
    out["neutral"] = min(1.0, out["neutral"] + nps * (1 - out["neutral"]))
    t = sum(out.values())
    return {lb: v / t for lb, v in out.items()}


rows = load_rows("test-expanded-features-full.jsonl")
print(f"rows: {len(rows)}")


def lm_scores(r, head=head_orig):
    return predict_head(r["features"], head).get("scores") or {lb: 1 / 3 for lb in LABELS}


def run(fn):
    per = defaultdict(list)
    for r in rows:
        per[f"{r['dataset']}/{r['condition']}"].append((IDX[r["truth"]], label_of(fn(r))))
    flat = [p for c in per for p in per[c]]
    m = full_metrics([g for g, _ in flat], [p for _, p in flat])
    m["chsims"] = full_metrics(
        [g for c in per if c.startswith("chsims") for g, _ in per[c]],
        [p for c in per if c.startswith("chsims") for _, p in per[c]])
    m["cmma"] = full_metrics(
        [g for c in per if c.startswith("cmma") for g, _ in per[c]],
        [p for c in per if c.startswith("cmma") for _, p in per[c]])
    return m


def hh_of(r, head, av=False):
    uid = f"{r['dataset']}|{r['id']}"
    src = hidden_av if av else hidden_mixed
    if uid in src:
        return predict_hh(src[uid], head)
    return None


SYSTEMS = []


def add(name, fn):
    SYSTEMS.append((name, fn))


add("Light-MER 单独（基准）", lambda r: lm_scores(r))
add("Qwen 单独", lambda r: r["pq"] if r["pq"] else {lb: 1 / 3 for lb in LABELS})
add("LM-v2 单独", lambda r: lm_scores(r, head_v2))
add("LM 原型头 单独", lambda r: predict_proto(r["features"], head_proto) or {lb: 1 / 3 for lb in LABELS})
add("E0 = 0.5·LM + 0.5·Qwen", lambda r: avg(lm_scores(r), r["pq"] or {lb: 1 / 3 for lb in LABELS}))
add("E0(v2) = 0.5·LM-v2 + 0.5·Qwen",
    lambda r: avg(lm_scores(r, head_v2), r["pq"] or {lb: 1 / 3 for lb in LABELS}))
add("E3 = 熵加权(LM 原型, Qwen)",
    lambda r: entropy_fuse(predict_proto(r["features"], head_proto) or {lb: 1 / 3 for lb in LABELS},
                           r["pq"] or {lb: 1 / 3 for lb in LABELS}))


def routing(r):
    if r["condition"] == "no_text" or not r["pq"]:
        return lm_scores(r)
    return avg(lm_scores(r), r["pq"])


add("路由：缺文本→LM，其余→E0", routing)


def hh_route(r, head):
    s = hh_of(r, head)
    if r["condition"] == "no_text" or s is None:
        return lm_scores(r)
    return avg(lm_scores(r), s)


add("HH-v1 单独（含文字泄漏）", lambda r: hh_of(r, hh1) or lm_scores(r))
add("HH-v2 单独（含文字泄漏）", lambda r: hh_of(r, hh2) or lm_scores(r))
add("HH-v1 + 路由（含文字泄漏）", lambda r: hh_route(r, hh1))
add("HH-v2 + 路由（含文字泄漏）", lambda r: hh_route(r, hh2))
add("HH-v1 只用音视频隐状态", lambda r: hh_of(r, hh1, av=True) or lm_scores(r))

# ------------------------------------------------------------------ compute
results = {}
for name, fn in SYSTEMS:
    results[name] = run(fn)

BASE = results["Light-MER 单独（基准）"]


def fmt(v):
    return f"{v:.4f}"


def d(v, b):
    x = v - b
    return f"{x:+.4f}"


print(f"\n{'system':<32} {'准确率':>8} {'精准率':>8} {'召回率':>8} {'Macro-F1':>9}  "
      f"{'Δ准确':>8} {'Δ精准':>8} {'Δ召回':>8} {'ΔF1':>8}")
print("-" * 118)
for name, _ in SYSTEMS:
    m = results[name]
    print(f"{name:<32} {fmt(m['acc']):>8} {fmt(m['precision']):>8} {fmt(m['recall']):>8} "
          f"{fmt(m['macro_f1']):>9}  {d(m['acc'], BASE['acc']):>8} "
          f"{d(m['precision'], BASE['precision']):>8} {d(m['recall'], BASE['recall']):>8} "
          f"{d(m['macro_f1'], BASE['macro_f1']):>8}")

print("\n=== 分数据集 Macro-F1（相对基准的差值）===")
print(f"{'system':<32} {'CH-SIMS':>9} {'Δ':>8} {'CMMA':>9} {'Δ':>8}")
print("-" * 72)
for name, _ in SYSTEMS:
    m = results[name]
    print(f"{name:<32} {fmt(m['chsims']['macro_f1']):>9} "
          f"{d(m['chsims']['macro_f1'], BASE['chsims']['macro_f1']):>8} "
          f"{fmt(m['cmma']['macro_f1']):>9} "
          f"{d(m['cmma']['macro_f1'], BASE['cmma']['macro_f1']):>8}")

print("\n=== 基准逐类（精准率/召回率/F1）===")
for lb in LABELS:
    c = BASE["per_class"][lb]
    print(f"  {lb:<9} P={c['p']:.4f}  R={c['r']:.4f}  F1={c['f1']:.4f}")

print("\n=== E0 逐类 ===")
for lb in LABELS:
    c = results["E0 = 0.5·LM + 0.5·Qwen"]["per_class"][lb]
    print(f"  {lb:<9} P={c['p']:.4f}  R={c['r']:.4f}  F1={c['f1']:.4f}")

out = {name: {k: v for k, v in m.items()} for name, m in results.items()}
p = ROOT / "docs/results/metric-table-vs-baseline.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {p}")
