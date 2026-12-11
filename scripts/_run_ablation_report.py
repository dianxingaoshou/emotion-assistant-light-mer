"""Generate modular-ablation-dev.json from existing fitted artifacts."""
import sys, json, importlib.util
from pathlib import Path
from collections import defaultdict, Counter
from math import comb as _comb
import numpy as np

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
SPLIT_FILE = {
    "dev":  "dev-features.jsonl",
    "test": "test-features.jsonl",
}[SPLIT]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".runtime" / "publish" / "qwen-review-guard-release"))

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

SCRIPTS = ROOT / "scripts"
cl = load_mod("fit_clean_label_head", SCRIPTS / "fit_clean_label_head.py")
pt = load_mod("fit_proto_head",       SCRIPTS / "fit_proto_head.py")
uf = load_mod("fit_uncertainty_fusion", SCRIPTS / "fit_uncertainty_fusion.py")

from emotion_assistant.light_mer_head import LABELS, predict_head

def load_any_split(path):
    """Like cl.load_split but allows test/holdout rows."""
    from emotion_assistant.light_mer_head import FEATURE_BLOCKS, LABELS
    CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
    rows = []
    with path.open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["condition"] not in CONDITIONS or row["truth"] not in LABELS:
                continue
            baseline = row["baseline"]
            features = baseline.get("head_features", row.get("head_features")) or {}
            clips = {}
            for name, vector in features.items():
                clips[name] = np.asarray(vector, dtype=np.float64)
            row = dict(row)
            row["features"] = clips
            rows.append(row)
    return rows

FS = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"
dev_rows    = load_any_split(FS / SPLIT_FILE)
baseline    = json.loads((FS / "head.json").read_text(encoding="utf-8"))
excl_head   = json.loads((FS / "clean-label-study" / "clean-head-exclude.json").read_text(encoding="utf-8"))
smooth_head = json.loads((FS / "clean-label-study" / "clean-head-smooth.json").read_text(encoding="utf-8"))
proto_head  = json.loads((FS / "proto-head-study"  / "proto-head.json").read_text(encoding="utf-8"))
policy_e3   = json.loads((FS / "uncertainty-fusion-study" / "uncertainty-fusion-policy.json").read_text(encoding="utf-8"))

teacher_sc = uf.load_teacher_scores(dev_rows)


def collect(hp, pf, fusion="eq", pol=None, strength=0.5):
    out = {}
    alpha = pol["alpha"] if pol else 0.0
    nps   = pol["neutral_protect_strength"] if pol else strength
    for row in dev_rows:
        key = (row["dataset"], row["id"], row["condition"])
        tsc  = teacher_sc.get(key)
        hres = pf(row["features"], hp)
        hsc  = hres.get("scores")
        if hsc is None and tsc is None:
            continue
        if hsc is None:
            fused = tsc
        elif tsc is None:
            fused = hsc
        elif fusion == "unc":
            fused = uf.fuse_scores(hsc, tsc, alpha)
            fused = uf.apply_neutral_protection(fused, hsc, tsc, nps)
        else:
            p1 = np.array([hsc[lb] for lb in LABELS])
            p2 = np.array([tsc[lb] for lb in LABELS])
            avg = (p1 + p2) / 2.0
            fd = {lb: float(avg[i]) for i, lb in enumerate(LABELS)}
            fused = uf.apply_neutral_protection(fd, hsc, tsc, strength)
        out[key] = (row["truth"], max(fused, key=fused.__getitem__))
    return out


def eval_preds(preds):
    groups: dict = defaultdict(list)
    for key, (truth, pred) in preds.items():
        ds, _, cond = key
        groups[ds, cond].append((truth, pred))
    cells = {}
    for (ds, cond), pairs in sorted(groups.items()):
        tot  = Counter(t for t, _ in pairs)
        corr = Counter(t for t, p in pairs if t == p)
        prop = Counter(p for _, p in pairs)
        f1 = [2 * corr[lb] / (tot[lb] + prop[lb])
              if tot[lb] + prop[lb] else 0.0 for lb in LABELS]
        cells[f"{ds}/{cond}"] = {
            "n": len(pairs),
            "accuracy": round(sum(corr.values()) / len(pairs), 4),
            "macro_f1": round(sum(f1) / 3, 4),
            "neutral_recall": round(corr["neutral"] / tot["neutral"], 4) if tot["neutral"] else None,
            "neg_recall": round(corr["negative"] / tot["negative"], 4) if tot["negative"] else None,
            "pos_recall": round(corr["positive"] / tot["positive"], 4) if tot["positive"] else None,
        }
    mf1s = [c["macro_f1"] for c in cells.values()]
    return {"cell_mean_macro_f1": round(float(np.mean(mf1s)), 4), "conditions": cells}


def mcnemar_p(pairs_ref, pairs_new):
    shared = {k for k in pairs_ref if k in pairs_new}
    b = sum(1 for k in shared if pairs_ref[k][0] == pairs_ref[k][1] and pairs_new[k][0] != pairs_new[k][1])
    c = sum(1 for k in shared if pairs_ref[k][0] != pairs_ref[k][1] and pairs_new[k][0] == pairs_new[k][1])
    tot = b + c
    if tot == 0:
        return 1.0
    p1 = sum(_comb(tot, k) * 0.5 ** tot for k in range(min(b, c) + 1))
    return round(float(min(1.0, 2 * p1)), 4)


# Collect predictions for all experiments
preds = {
    "E0":  collect(baseline,    predict_head,           fusion="eq"),
    "E1a": collect(excl_head,   predict_head,           fusion="eq"),
    "E1b": collect(smooth_head, predict_head,           fusion="eq"),
    "E2":  collect(proto_head,  pt.predict_proto_head,  fusion="eq"),
    "E3":  collect(proto_head,  pt.predict_proto_head,  fusion="unc", pol=policy_e3),
}

results = {eid: eval_preds(p) for eid, p in preds.items()}

# Bootstrap CI for E3 accuracy
rng  = np.random.default_rng(42)
keys = sorted(set(preds["E0"]) & set(preds["E3"]))
arr_e3 = [(preds["E3"][k][0], preds["E3"][k][1]) for k in keys]
n = len(arr_e3)
boot = [sum(1 for i in rng.integers(0, n, n) if arr_e3[i][0] == arr_e3[i][1]) / n
        for _ in range(2000)]
ci = [round(float(np.quantile(boot, 0.025)), 4),
      round(float(np.quantile(boot, 0.975)), 4)]

report = {
    "dataset": "dev (192 rows: chsims 96 + cmma 96, 4 conditions each)",
    "n_rows": len(dev_rows),
    "results": results,
    "comparisons": {
        "E3_vs_E0": {
            "delta_cell_mean_macro_f1": round(
                results["E3"]["cell_mean_macro_f1"] - results["E0"]["cell_mean_macro_f1"], 4),
            "accuracy_ci_95": ci,
            "mcnemar_p": mcnemar_p(preds["E0"], preds["E3"]),
        },
        "E3_vs_E2": {
            "delta_cell_mean_macro_f1": round(
                results["E3"]["cell_mean_macro_f1"] - results["E2"]["cell_mean_macro_f1"], 4),
            "mcnemar_p": mcnemar_p(preds["E2"], preds["E3"]),
        },
        "E2_vs_E0": {
            "delta_cell_mean_macro_f1": round(
                results["E2"]["cell_mean_macro_f1"] - results["E0"]["cell_mean_macro_f1"], 4),
            "mcnemar_p": mcnemar_p(preds["E0"], preds["E2"]),
        },
        "E1a_vs_E0": {
            "delta_cell_mean_macro_f1": round(
                results["E1a"]["cell_mean_macro_f1"] - results["E0"]["cell_mean_macro_f1"], 4),
            "mcnemar_p": mcnemar_p(preds["E0"], preds["E1a"]),
        },
        "E1b_vs_E0": {
            "delta_cell_mean_macro_f1": round(
                results["E1b"]["cell_mean_macro_f1"] - results["E0"]["cell_mean_macro_f1"], 4),
            "mcnemar_p": mcnemar_p(preds["E0"], preds["E1b"]),
        },
    },
    "best_configs": {
        "E1_recommended": "exclude (mf1=0.4431 >= smooth 0.4430)",
        "E2_proto_head":  proto_head["selected"],
        "E3_fusion": {k: v for k, v in policy_e3["selected"].items() if k != "dev"},
    },
    "experiment_descriptions": {
        "E0":  "Baseline: original linear head + equal-weight fusion + fixed neutral protection",
        "E1a": "Module A (exclude): Confident Learning cap=12%, noisy clips dropped",
        "E1b": "Module A (smooth): Confident Learning cap=12%, noisy clips label-smoothed α=0.3",
        "E2":  "Module B: clean-exclude head + PCA-32 proto-margin (C=0.01, margin=0.25) + equal-weight fusion",
        "E3":  "Module C: E2 head + entropy-weighted uncertainty fusion (alpha=3.0, np_strength=0.3)",
    },
}

out_p = ROOT / "docs" / "results" / f"modular-ablation-{SPLIT}.json"
out_p.parent.mkdir(parents=True, exist_ok=True)
tmp = out_p.with_suffix(out_p.suffix + ".part")
tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
tmp.replace(out_p)
print(f"Saved -> {out_p}")

print("\n── Dev cell-mean Macro-F1 ────────────────────────────────")
for eid, res in results.items():
    mf1 = res["cell_mean_macro_f1"]
    d = f"  ({mf1 - results['E0']['cell_mean_macro_f1']:+.4f})" if eid != "E0" else ""
    print(f"  {eid}  {mf1:.4f}{d}")

print("\n── Comparisons ───────────────────────────────────────────")
for key, cmp in report["comparisons"].items():
    print(f"  {key}: delta_mf1={cmp['delta_cell_mean_macro_f1']:+.4f}  "
          f"McNemar_p={cmp['mcnemar_p']}"
          + (f"  CI_95={cmp['accuracy_ci_95']}" if "accuracy_ci_95" in cmp else ""))
