"""Evaluate hidden-state head + condition-aware routing on 400-row expanded test.

Strategy:
  - no_text: LM orig head alone (Qwen 极偏 neutral，不融合)
  - complete/no_audio/no_visual: Hidden head softmax replaces Qwen softmax, equal-weight fusion with LM orig head
"""
import json, importlib.util, sys
from pathlib import Path
import numpy as np
from collections import Counter, defaultdict
from math import comb as C

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
HH_STUDY = STUDY / "qwen-hidden-head-study"

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

lmh = _load("light_mer_head",
    ROOT / ".runtime/publish/qwen-review-guard-release/emotion_assistant/light_mer_head.py")
LABELS = tuple(lmh.LABELS)
predict_orig = lmh.predict_head

head_orig = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
head_hh   = json.loads((HH_STUDY / "qwen-hidden-head.json").read_text(encoding="utf-8"))

# load hidden-state cache
npz = np.load(HH_STUDY / "qwen-hidden-test-expanded.npz", allow_pickle=True)
hidden_map = {uid: (h, lbl) for uid, h, lbl in zip(npz["ids"], npz["hidden"], npz["labels"])}
print(f"Loaded {len(hidden_map)} hidden states from expanded cache")

def predict_hidden_head(hidden_vec, head):
    scaler_mean = np.array(head["scaler_mean"])
    scaler_scale = np.array(head["scaler_scale"])
    normed = (hidden_vec - scaler_mean) / scaler_scale
    coef = np.array(head["coef"])
    intercept = np.array(head["intercept"])
    logits = coef @ normed + intercept
    exp_v = np.exp(logits - logits.max())
    probs = exp_v / exp_v.sum()
    return {lb: float(probs[i]) for i, lb in enumerate(LABELS)}

def metrics(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    fs = [2*corr[lb]/(tot[lb]+prop[lb]) if tot[lb]+prop[lb] else 0 for lb in LABELS]
    return {
        "mf1": round(sum(fs)/3, 4),
        "acc": round(sum(corr.values())/len(pairs), 4),
        "neg": round(corr["negative"]/tot["negative"], 4) if tot["negative"] else 0,
        "neu": round(corr["neutral"]/tot["neutral"], 4) if tot["neutral"] else 0,
        "pos": round(corr["positive"]/tot["positive"], 4) if tot["positive"] else 0,
    }

CONDS = ("complete", "no_audio", "no_text", "no_visual")
rows = []
seen = set()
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
print(f"Loaded {len(rows)} rows from test-expanded-features-full.jsonl")

grp = defaultdict(lambda: defaultdict(list))
skip_no_hidden = 0

for row in rows:
    cell  = f"{row['dataset']}/{row['condition']}"
    truth = row["truth"]
    feats = row["features"]
    cond  = row["condition"]
    uid   = f"{row['dataset']}|{row['id']}"

    # LM orig head scores
    sc_lm = predict_orig(feats, head_orig).get("scores", {lb: 1/3 for lb in LABELS})
    grp["lm_orig"][cell].append((truth, max(sc_lm, key=sc_lm.__getitem__)))

    # Routing strategy:
    if cond == "no_text":
        # no_text: LM alone (Qwen 极偏 neutral)
        pred = max(sc_lm, key=sc_lm.__getitem__)
        grp["hh_routing"][cell].append((truth, pred))
    else:
        # complete/no_audio/no_visual: HH replaces Qwen, equal-weight fusion with LM
        if uid not in hidden_map:
            skip_no_hidden += 1
            # fallback to LM alone
            pred = max(sc_lm, key=sc_lm.__getitem__)
            grp["hh_routing"][cell].append((truth, pred))
            continue
        h_vec, _ = hidden_map[uid]
        sc_hh = predict_hidden_head(h_vec, head_hh)
        # equal-weight fusion: (LM + HH) / 2
        sc_fused = {lb: (sc_lm[lb] + sc_hh[lb]) / 2 for lb in LABELS}
        pred = max(sc_fused, key=sc_fused.__getitem__)
        grp["hh_routing"][cell].append((truth, pred))

if skip_no_hidden > 0:
    print(f"Warning: {skip_no_hidden} rows missing hidden states, fell back to LM alone")

# Also compute E0 baseline for comparison
for row in rows:
    cell  = f"{row['dataset']}/{row['condition']}"
    truth = row["truth"]
    feats = row["features"]
    sc_lm = predict_orig(feats, head_orig).get("scores", {lb: 1/3 for lb in LABELS})
    q_raw = row.get("baseline", {}).get("scores")
    if q_raw:
        total = sum(q_raw.get(lb, 0) for lb in LABELS)
        if total > 1e-12:
            q = {lb: float(q_raw.get(lb, 0))/total for lb in LABELS}
            eq0 = {lb: (sc_lm[lb] + q[lb]) / 2 for lb in LABELS}
            grp["e0"][cell].append((truth, max(eq0, key=eq0.__getitem__)))

print("\n  === 隐状态头+路由 vs E0 vs LM单独 (chsims) ===")
print(f"  {'条件':<18} {'LM原头':>8} {'E0':>8} {'HH+路由':>8}")
print("  " + "-"*50)
cells_ch = [f"chsims/{c}" for c in CONDS]
vals_lm, vals_e0, vals_hh = [], [], []
for cell in cells_ch:
    ml  = metrics(grp["lm_orig"][cell])["mf1"]
    me0 = metrics(grp["e0"].get(cell, grp["lm_orig"][cell]))["mf1"]
    mhh = metrics(grp["hh_routing"].get(cell, grp["lm_orig"][cell]))["mf1"]
    vals_lm.append(ml); vals_e0.append(me0); vals_hh.append(mhh)
    print(f"  {cell:<18} {ml:>8.4f} {me0:>8.4f} {mhh:>8.4f}")
print("  " + "-"*50)
print(f"  {'chsims mean':<18} {np.mean(vals_lm):>8.4f} {np.mean(vals_e0):>8.4f} {np.mean(vals_hh):>8.4f}")

def mcnemar_p(a, b):
    b01 = sum(1 for (t,p1),(_,p2) in zip(a,b) if p1==t and p2!=t)
    b10 = sum(1 for (t,p1),(_,p2) in zip(a,b) if p1!=t and p2==t)
    n = b01 + b10
    if n == 0: return 1.0, b01, b10
    k = min(b01, b10)
    p = sum(C(n,i) for i in range(k+1)) / 2**n * 2
    return min(p, 1.0), b01, b10

flat = lambda s: [p for c in cells_ch for p in grp[s].get(c, [])]
p1, b01, b10 = mcnemar_p(flat("hh_routing"), flat("e0"))
p2, _, _     = mcnemar_p(flat("hh_routing"), flat("lm_orig"))
print(f"\n  McNemar chsims (256行) HH+路由 vs E0:      p={p1:.4f}  (HH+/E0-={b01}, E0+/HH-={b10})")
print(f"  McNemar chsims (256行) HH+路由 vs LM:      p={p2:.4f}")

# per-condition detail
print("\n  === chsims 逐条件详情 ===")
print(f"  {'条件':<12} {'系统':<12} {'mf1':>6} {'acc':>6} {'neg':>6} {'neu':>6} {'pos':>6}")
for cond in CONDS:
    cell = f"chsims/{cond}"
    for s in ["lm_orig", "e0", "hh_routing"]:
        m = metrics(grp[s].get(cell, grp["lm_orig"][cell]))
        print(f"  {cond:<12} {s:<12} {m['mf1']:>6.4f} {m['acc']:>6.4f} {m['neg']:>6.3f} {m['neu']:>6.3f} {m['pos']:>6.3f}")

# save result
result = {
    "strategy": "no_text: LM alone; complete/no_audio/no_visual: (LM + HH) / 2",
    "chsims_mean_mf1": {
        "lm_orig":    round(np.mean(vals_lm), 4),
        "e0":         round(np.mean(vals_e0), 4),
        "hh_routing": round(np.mean(vals_hh), 4),
    },
    "mcnemar": {
        "hh_routing_vs_e0":  {"p": round(p1, 4), "hh_only_right": b01, "e0_only_right": b10},
        "hh_routing_vs_lm":  {"p": round(p2, 4)},
    },
}
out = ROOT / "docs/results/hidden-routing-expanded-test.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved: {out}")
