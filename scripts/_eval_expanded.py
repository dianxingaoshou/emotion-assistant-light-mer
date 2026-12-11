"""Evaluate LM-orig / LM-proto / E0 / E3 on the 400-row expanded test set."""
import json, importlib.util
from pathlib import Path
import numpy as np
from collections import Counter, defaultdict
from math import comb as C

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

lmh = _load("light_mer_head",
    ROOT / ".runtime/publish/qwen-review-guard-release/emotion_assistant/light_mer_head.py")
LABELS = tuple(lmh.LABELS)
design_vector = lmh.design_vector
predict_orig  = lmh.predict_head

PROTO_HEAD_VERSION = "light-mer-proto-head-v2"
LABEL_TO_IDX = {lb: i for i, lb in enumerate(LABELS)}

def pca_transform(vec, pca):
    return np.asarray(pca["components"]) @ vec

def proto_distance_features(features, blocks, statistics, pca, prototypes):
    fused_vec = features.get("fused")
    if fused_vec is None or "fused" not in statistics:
        return [0.0, 0.0, 0.0]
    center = np.asarray(statistics["fused"]["mean"])
    scale  = np.asarray(statistics["fused"]["scale"])
    normed = (np.asarray(fused_vec, dtype=np.float64) - center) / scale
    reduced = pca_transform(normed, pca)
    return [0.0 if prototypes.get(lb) is None
            else float(np.linalg.norm(reduced - np.asarray(prototypes[lb])))
            for lb in LABELS]

def predict_proto_head(features, profile):
    if profile.get("version") != PROTO_HEAD_VERSION:
        raise ValueError(f"wrong version: {profile.get('version')}")
    blocks = tuple(profile["blocks"])
    if not features or not any(features.get(b) is not None for b in blocks):
        return {"label": None, "scores": None}
    statistics = profile["statistics"]
    vec_base    = design_vector(features, blocks, statistics)
    coef        = np.asarray(profile["coefficients"])
    logits_base = coef @ np.asarray(vec_base) + np.asarray(profile["intercepts"])
    pca      = profile.get("pca")
    pca_pros = {lb: np.asarray(v) for lb, v in profile.get("pca_prototypes", {}).items()}
    proto_coef = np.asarray(profile.get("proto_coef", [0.0, 0.0, 0.0]))
    proto_bias = float(profile.get("proto_bias", 0.0))
    if pca and pca_pros:
        dists  = np.asarray(proto_distance_features(features, blocks, statistics, pca, pca_pros))
        logits = logits_base + proto_coef @ dists + proto_bias
    else:
        logits = logits_base
    margin  = float(profile.get("neutral_margin", 0.0))
    adj     = logits.copy()
    adj[LABEL_TO_IDX["neutral"]] -= margin
    exp_v   = np.exp(adj - adj.max())
    probs   = exp_v / exp_v.sum()
    scores  = {lb: float(probs[i]) for i, lb in enumerate(LABELS)}
    return {"label": max(scores, key=scores.__getitem__), "scores": scores}

head_orig  = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
head_proto = json.loads((STUDY / "proto-head-study/proto-head.json").read_text(encoding="utf-8"))

def entropy_fuse(sc1, sc2, alpha=3.0, nps=0.3):
    p1 = np.clip([sc1[lb] for lb in LABELS], 1e-12, 1); p1 /= p1.sum()
    p2 = np.clip([sc2[lb] for lb in LABELS], 1e-12, 1); p2 /= p2.sum()
    u1 = float(-np.dot(p1, np.log(p1)) / np.log(3))
    u2 = float(-np.dot(p2, np.log(p2)) / np.log(3))
    w1 = (1-u1)**alpha; w2 = (1-u2)**alpha; tot = w1 + w2
    comb = (w1*p1 + w2*p2) / tot if tot > 1e-12 else (p1+p2)/2
    fused = {lb: float(comb[i]) for i, lb in enumerate(LABELS)}
    fused["neutral"] = min(1.0, fused["neutral"] + nps*(1-fused["neutral"]))
    t = sum(fused.values())
    return {lb: v/t for lb, v in fused.items()}

def metrics(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    fs   = [2*corr[lb]/(tot[lb]+prop[lb]) if tot[lb]+prop[lb] else 0 for lb in LABELS]
    return {
        "mf1": round(sum(fs)/3, 4),
        "acc": round(sum(corr.values())/len(pairs), 4),
        "neg": round(corr["negative"]/tot["negative"], 4) if tot["negative"] else 0,
        "neu": round(corr["neutral"]/tot["neutral"], 4) if tot["neutral"] else 0,
        "pos": round(corr["positive"]/tot["positive"], 4) if tot["positive"] else 0,
    }

CONDS = ("complete", "no_audio", "no_text", "no_visual")
rows = []; seen = set()
for line in open(STUDY / "test-expanded-features-full.jsonl", encoding="utf-8-sig"):
    if not line.strip(): continue
    r = json.loads(line)
    k = (r["dataset"], r["id"], r["condition"])
    if k in seen or r.get("condition") not in CONDS or r.get("truth") not in LABELS:
        continue
    seen.add(k)
    feats = r.get("baseline", {}).get("head_features") or {}
    r["features"] = {k2: np.asarray(v, dtype=np.float64) for k2, v in feats.items()}
    rows.append(r)
print(f"Loaded {len(rows)} rows")

grp = defaultdict(lambda: defaultdict(list))
for row in rows:
    cell  = f"{row['dataset']}/{row['condition']}"
    truth = row["truth"]
    feats = row["features"]
    sc_o = predict_orig(feats, head_orig).get("scores", {lb: 1/3 for lb in LABELS})
    sc_p = predict_proto_head(feats, head_proto).get("scores", {lb: 1/3 for lb in LABELS})
    grp["lm_orig"][cell].append((truth, max(sc_o, key=sc_o.__getitem__)))
    grp["lm_proto"][cell].append((truth, max(sc_p, key=sc_p.__getitem__)))
    q_raw = row.get("baseline", {}).get("scores")
    if q_raw:
        total = sum(q_raw.get(lb, 0) for lb in LABELS)
        if total > 1e-12:
            q = {lb: float(q_raw.get(lb, 0))/total for lb in LABELS}
            eq0 = {lb: (sc_o[lb]+q[lb])/2 for lb in LABELS}
            grp["e0"][cell].append((truth, max(eq0, key=eq0.__getitem__)))
            fus = entropy_fuse(sc_p, q)
            grp["e3"][cell].append((truth, max(fus, key=fus.__getitem__)))

SYSS = ["lm_orig", "lm_proto", "e0", "e3"]
print(f"\n  {'条件':<28} {'LM原头':>8} {'LM原型':>8} {'E0':>8} {'E3':>8}")
print("  " + "-"*62)
all_cells = sorted(grp["lm_orig"].keys())
agg = {s: [] for s in SYSS}; ch = {s: [] for s in SYSS}
for cell in all_cells:
    vals = {s: metrics(grp[s].get(cell, grp["lm_orig"][cell]))["mf1"] for s in SYSS}
    for s in SYSS:
        agg[s].append(vals[s])
        if cell.startswith("chsims"):
            ch[s].append(vals[s])
    print(f"  {cell:<28} {vals['lm_orig']:>8.4f} {vals['lm_proto']:>8.4f} {vals['e0']:>8.4f} {vals['e3']:>8.4f}")
print("  " + "-"*62)
print(f"  {'全量 cell-mean':<28} {np.mean(agg['lm_orig']):>8.4f} {np.mean(agg['lm_proto']):>8.4f} {np.mean(agg['e0']):>8.4f} {np.mean(agg['e3']):>8.4f}")
print(f"  {'chsims only mean':<28} {np.mean(ch['lm_orig']):>8.4f} {np.mean(ch['lm_proto']):>8.4f} {np.mean(ch['e0']):>8.4f} {np.mean(ch['e3']):>8.4f}")

print("\n  === chsims 逐条件详情 (n=64/条件) ===")
print(f"  {'条件':<12} {'系统':<10} {'mf1':>6} {'acc':>6} {'neg':>6} {'neu':>6} {'pos':>6}")
for cond in CONDS:
    cell = f"chsims/{cond}"
    for s in SYSS:
        m = metrics(grp[s].get(cell, grp["lm_orig"][cell]))
        print(f"  {cond:<12} {s:<10} {m['mf1']:>6.4f} {m['acc']:>6.4f} {m['neg']:>6.3f} {m['neu']:>6.3f} {m['pos']:>6.3f}")

def mcnemar_p(a, b):
    b01 = sum(1 for (t,p1),(_,p2) in zip(a,b) if p1==t and p2!=t)
    b10 = sum(1 for (t,p1),(_,p2) in zip(a,b) if p1!=t and p2==t)
    n = b01 + b10
    if n == 0: return 1.0, b01, b10
    k = min(b01, b10)
    p = sum(C(n,i) for i in range(k+1)) / 2**n * 2
    return min(p, 1.0), b01, b10

# --- condition-aware routing: no_text -> LM alone, else E0 ---
for row in rows:
    cell  = f"{row['dataset']}/{row['condition']}"
    truth = row["truth"]
    feats = row["features"]
    sc_o = predict_orig(feats, head_orig).get("scores", {lb: 1/3 for lb in LABELS})
    if row["condition"] == "no_text":
        pred = max(sc_o, key=sc_o.__getitem__)
    else:
        q_raw = row.get("baseline", {}).get("scores")
        if q_raw:
            total = sum(q_raw.get(lb, 0) for lb in LABELS)
            if total > 1e-12:
                q = {lb: float(q_raw.get(lb, 0))/total for lb in LABELS}
                eq0 = {lb: (sc_o[lb]+q[lb])/2 for lb in LABELS}
                pred = max(eq0, key=eq0.__getitem__)
            else:
                pred = max(sc_o, key=sc_o.__getitem__)
        else:
            pred = max(sc_o, key=sc_o.__getitem__)
    grp["routing"][cell].append((truth, pred))

SYSS_EXT = SYSS + ["routing"]
print("\n  === 条件路由结果 (no_text->LM, 其余->E0) ===")
print(f"  {'条件':<28} {'LM原头':>8} {'E0':>8} {'E3':>8} {'路由':>8}")
print("  " + "-"*58)
ch_r = []
for cell in [f"chsims/{c}" for c in CONDS]:
    ml = metrics(grp["lm_orig"][cell])["mf1"]
    me0 = metrics(grp["e0"].get(cell, grp["lm_orig"][cell]))["mf1"]
    me3 = metrics(grp["e3"].get(cell, grp["lm_orig"][cell]))["mf1"]
    mr  = metrics(grp["routing"].get(cell, grp["lm_orig"][cell]))["mf1"]
    ch_r.append(mr)
    print(f"  {cell:<28} {ml:>8.4f} {me0:>8.4f} {me3:>8.4f} {mr:>8.4f}")
print("  " + "-"*58)
print(f"  {'chsims mean':<28} {np.mean(ch['lm_orig']):>8.4f} {np.mean(ch['e0']):>8.4f} {np.mean(ch['e3']):>8.4f} {np.mean(ch_r):>8.4f}")

cells_ch = [f"chsims/{c}" for c in CONDS]
flat = lambda s: [p for c in cells_ch for p in grp[s].get(c, [])]
p1, b01, b10 = mcnemar_p(flat("e3"),     flat("e0"))
p2, _, _     = mcnemar_p(flat("e3"),     flat("lm_orig"))
p3, _, _     = mcnemar_p(flat("routing"),flat("e0"))
p4, _, _     = mcnemar_p(flat("routing"),flat("lm_orig"))
print(f"\n  McNemar chsims pooled (256 rows) E3 vs E0:          p={p1:.4f}  (E3+/E0-={b01}, E0+/E3-={b10})")
print(f"  McNemar chsims pooled (256 rows) E3 vs LM-orig:     p={p2:.4f}")
p3v,b01v,b10v = mcnemar_p(flat("routing"), flat("e0"))
print(f"  McNemar chsims pooled (256 rows) Routing vs E0:     p={p3v:.4f}  (R+/E0-={b01v}, E0+/R-={b10v})")
p4v,_,_ = mcnemar_p(flat("routing"), flat("lm_orig"))
print(f"  McNemar chsims pooled (256 rows) Routing vs LM:     p={p4v:.4f}")

# save results JSON
result = {}
for cell in all_cells:
    result[cell] = {}
    for s in SYSS_EXT:
        result[cell][s] = metrics(grp[s].get(cell, grp["lm_orig"][cell]))
out = ROOT / "docs/results/expanded-test-eval.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved: {out}")
