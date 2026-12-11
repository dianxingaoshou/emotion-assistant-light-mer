"""Full 400-row re-evaluation: LM-v2 / E0(v2) / conditional routing / hidden-head-v2 + routing.

Four systems on test-expanded-features-full.jsonl (400 rows = 100 clips × 4 conditions):
  lm_v2        : LM head-v2 alone
  e0_v2        : (LM-v2 + Qwen raw) / 2
  routing_v2   : no_text -> LM-v2; else -> E0(v2)
  hh_v2_route  : no_text -> LM-v2; else -> (LM-v2 + HH-v2) / 2

Per-condition and pooled Macro-F1; McNemar(hh_v2_route vs routing_v2).

Run from project root:
    .runtime/chsims-teacher/venv/Scripts/python.exe -I scripts/_eval_full_v2.py
"""
import importlib.util, json, sys
from pathlib import Path
from collections import Counter, defaultdict
from math import comb as C

import numpy as np

ROOT  = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"
HH    = STUDY / "qwen-hidden-head-study"
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))
sys.path.insert(0, str(ROOT))


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lmh    = _load_mod("light_mer_head",
         ROOT / ".runtime/publish/qwen-review-guard-release/emotion_assistant/light_mer_head.py")
LABELS = tuple(lmh.LABELS)
predict_lm = lmh.predict_head

head_v2 = json.loads((STUDY / "head-v2.json").read_text(encoding="utf-8"))
head_hh_v2 = json.loads((HH / "qwen-hidden-head-v2.json").read_text(encoding="utf-8"))

npz = np.load(HH / "qwen-hidden-test-expanded.npz", allow_pickle=True)
hidden_map = {uid: h.astype(np.float64)
              for uid, h in zip(npz["ids"].tolist(), npz["hidden"])}
print(f"Hidden states loaded: {len(hidden_map)}")


# ---------------------------------------------------------------------------

def predict_hh(hidden_vec, head):
    mean  = np.array(head["scaler_mean"])
    scale = np.array(head["scaler_scale"])
    normed = (hidden_vec - mean) / scale
    logits = np.array(head["coef"]) @ normed + np.array(head["intercept"])
    exp_v  = np.exp(logits - logits.max())
    probs  = exp_v / exp_v.sum()
    return {lb: float(probs[i]) for i, lb in enumerate(LABELS)}


def avg_fuse(sc1, sc2):
    return {lb: (sc1[lb] + sc2[lb]) / 2 for lb in LABELS}


def argmax(scores):
    return max(scores, key=scores.__getitem__)


def metrics(pairs):
    tot  = Counter(t for t, _ in pairs)
    prop = Counter(p for _, p in pairs)
    corr = Counter(t for t, p in pairs if t == p)
    fs   = [2*corr[lb]/(tot[lb]+prop[lb]) if tot[lb]+prop[lb] else 0 for lb in LABELS]
    return {
        "mf1":  round(sum(fs)/3, 4),
        "acc":  round(sum(corr.values())/len(pairs), 4),
        "neg":  round(corr["negative"]/tot["negative"], 4) if tot["negative"] else 0,
        "neu":  round(corr["neutral"] /tot["neutral"],  4) if tot["neutral"]  else 0,
        "pos":  round(corr["positive"]/tot["positive"], 4) if tot["positive"] else 0,
    }


def mcnemar_p(a, b):
    b01 = sum(1 for (t,p1),(_,p2) in zip(a,b) if p1==t and p2!=t)
    b10 = sum(1 for (t,p1),(_,p2) in zip(a,b) if p1!=t and p2==t)
    n   = b01 + b10
    if n == 0:
        return 1.0, b01, b10
    k = min(b01, b10)
    p = sum(C(n,i) for i in range(k+1)) / 2**n * 2
    return min(p, 1.0), b01, b10


# ---------------------------------------------------------------------------
CONDS = ("complete", "no_audio", "no_text", "no_visual")
SYSS  = ("lm_v2", "e0_v2", "routing_v2", "hh_v2_route")

rows = []
seen = set()
for line in (STUDY / "test-expanded-features-full.jsonl").open(encoding="utf-8-sig"):
    if not line.strip():
        continue
    r = json.loads(line)
    k = (r["dataset"], r["id"], r["condition"])
    if k in seen or r.get("condition") not in CONDS or r.get("truth") not in LABELS:
        continue
    seen.add(k)
    feats = r.get("baseline", {}).get("head_features") or {}
    r["features"] = {fk: np.asarray(fv, dtype=np.float64) for fk, fv in feats.items()}
    rows.append(r)
print(f"Loaded {len(rows)} rows from test-expanded-features-full.jsonl")

grp = defaultdict(lambda: defaultdict(list))
n_missing_hh = 0

for row in rows:
    cell  = f"{row['dataset']}/{row['condition']}"
    truth = row["truth"]
    feats = row["features"]
    cond  = row["condition"]
    uid   = f"{row['dataset']}|{row['id']}"

    sc_lm = predict_lm(feats, head_v2).get("scores") or {lb: 1/3 for lb in LABELS}

    # LM-v2 alone
    grp["lm_v2"][cell].append((truth, argmax(sc_lm)))

    # E0(v2): LM-v2 + Qwen raw
    q_raw = row.get("baseline", {}).get("scores")
    if q_raw:
        total = sum(q_raw.get(lb, 0) for lb in LABELS)
        if total > 1e-12:
            q = {lb: float(q_raw[lb])/total for lb in LABELS}
            sc_e0 = avg_fuse(sc_lm, q)
            grp["e0_v2"][cell].append((truth, argmax(sc_e0)))
        else:
            grp["e0_v2"][cell].append((truth, argmax(sc_lm)))
    else:
        grp["e0_v2"][cell].append((truth, argmax(sc_lm)))

    # routing_v2: no_text -> LM-v2; else -> E0(v2)
    if cond == "no_text":
        grp["routing_v2"][cell].append((truth, argmax(sc_lm)))
    else:
        last_e0 = grp["e0_v2"][cell][-1][1]
        grp["routing_v2"][cell].append((truth, last_e0))

    # hh_v2_route: no_text -> LM-v2; else -> (LM-v2 + HH-v2) / 2
    if cond == "no_text":
        grp["hh_v2_route"][cell].append((truth, argmax(sc_lm)))
    elif uid in hidden_map:
        sc_hh = predict_hh(hidden_map[uid], head_hh_v2)
        sc_fused = avg_fuse(sc_lm, sc_hh)
        grp["hh_v2_route"][cell].append((truth, argmax(sc_fused)))
    else:
        n_missing_hh += 1
        grp["hh_v2_route"][cell].append((truth, argmax(sc_lm)))

if n_missing_hh:
    print(f"Warning: {n_missing_hh} rows missing hidden states, fell back to LM-v2")

# ---------------------------------------------------------------------------
# Print per-condition Macro-F1
print(f"\n{'条件':<28} {'LM-v2':>8} {'E0(v2)':>8} {'路由v2':>8} {'HH+路由v2':>10}")
print("-"*66)

cells_all = sorted({c for s in grp.values() for c in s})
agg = {s: [] for s in SYSS}
agg_ch = {s: [] for s in SYSS}

for cell in cells_all:
    vals = {}
    for s in SYSS:
        pairs = grp[s].get(cell, grp["lm_v2"][cell])
        m = metrics(pairs)
        vals[s] = m["mf1"]
        agg[s].append(m["mf1"])
        if cell.startswith("chsims"):
            agg_ch[s].append(m["mf1"])
    print(f"{cell:<28} {vals['lm_v2']:>8.4f} {vals['e0_v2']:>8.4f} {vals['routing_v2']:>8.4f} {vals['hh_v2_route']:>10.4f}")

print("-"*66)
print(f"{'全量 cell-mean':<28} {np.mean(agg['lm_v2']):>8.4f} {np.mean(agg['e0_v2']):>8.4f} "
      f"{np.mean(agg['routing_v2']):>8.4f} {np.mean(agg['hh_v2_route']):>10.4f}")
print(f"{'chsims only mean':<28} {np.mean(agg_ch['lm_v2']):>8.4f} {np.mean(agg_ch['e0_v2']):>8.4f} "
      f"{np.mean(agg_ch['routing_v2']):>8.4f} {np.mean(agg_ch['hh_v2_route']):>10.4f}")

# ---------------------------------------------------------------------------
# Detailed per-condition breakdown
print(f"\n{'条件':<12} {'系统':<14} {'mf1':>6} {'acc':>6} {'neg':>6} {'neu':>6} {'pos':>6}")
print("-"*60)
for cond in CONDS:
    for ds in ("chsims",):
        cell = f"{ds}/{cond}"
        for s in SYSS:
            m = metrics(grp[s].get(cell, grp["lm_v2"][cell]))
            print(f"{cond:<12} {s:<14} {m['mf1']:>6.4f} {m['acc']:>6.4f} {m['neg']:>6.3f} {m['neu']:>6.3f} {m['pos']:>6.3f}")
        print()

# ---------------------------------------------------------------------------
# McNemar (chsims, 256 rows pooled)
cells_ch = [f"chsims/{c}" for c in CONDS]
flat = lambda s: [p for c in cells_ch for p in grp[s].get(c, [])]

p1, b01, b10 = mcnemar_p(flat("hh_v2_route"), flat("routing_v2"))
p2, _,   _   = mcnemar_p(flat("hh_v2_route"), flat("e0_v2"))
p3, _,   _   = mcnemar_p(flat("hh_v2_route"), flat("lm_v2"))
p4, _,   _   = mcnemar_p(flat("routing_v2"),  flat("lm_v2"))

print(f"\nMcNemar chsims (256行 pooled):")
print(f"  HH+路由v2 vs 路由v2:  p={p1:.4f}  (HH+/R-={b01}, R+/HH-={b10})")
print(f"  HH+路由v2 vs E0(v2):  p={p2:.4f}")
print(f"  HH+路由v2 vs LM-v2:   p={p3:.4f}")
print(f"  路由v2    vs LM-v2:   p={p4:.4f}")

# ---------------------------------------------------------------------------
# Save JSON result
result = {
    "systems": SYSS,
    "per_cell": {
        cell: {s: metrics(grp[s].get(cell, grp["lm_v2"][cell])) for s in SYSS}
        for cell in cells_all
    },
    "summary": {
        "all_cells_mean_mf1":   {s: round(float(np.mean(agg[s])),    4) for s in SYSS},
        "chsims_mean_mf1":      {s: round(float(np.mean(agg_ch[s])), 4) for s in SYSS},
    },
    "mcnemar_chsims_256": {
        "hh_v2_route_vs_routing_v2": {"p": round(p1,4), "hh_only_right": b01, "routing_only_right": b10},
        "hh_v2_route_vs_e0_v2":      {"p": round(p2,4)},
        "hh_v2_route_vs_lm_v2":      {"p": round(p3,4)},
        "routing_v2_vs_lm_v2":       {"p": round(p4,4)},
    },
}
out = ROOT / "docs/results/full-eval-v2.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nSaved: {out}")
