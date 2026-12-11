"""Paired bootstrap on the source-clean test subset, HH-v1 / HH-v2 vs LM and E0.

19 CH-SIMS + 36 CMMA clips is small enough that a bare point estimate misleads.
Resamples clips (not conditions) with replacement, 4000 draws.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_bootstrap_hidden_clean.py
"""
import json, sys
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS, predict_head

STUDY = T.STUDY
HH = STUDY / "qwen-hidden-head-study"
DEPLOYED = json.loads((STUDY / "head.json").read_text(encoding="utf-8"))
IDX = {lb: i for i, lb in enumerate(LABELS)}
DRAWS = 4000
SEED = 20261211


def load_jsonl(name):
    return [json.loads(l) for l in (STUDY / name).open(encoding="utf-8-sig") if l.strip()]


def macro_f1(truth, pred):
    tot = Counter(truth); prop = Counter(pred)
    corr = Counter(t for t, p in zip(truth, pred) if t == p)
    f1 = [2 * corr[i] / (tot[i] + prop[i]) if tot[i] + prop[i] else 0.0 for i in range(3)]
    return sum(f1) / 3


def predict_hh(vec, head):
    z = (vec - np.asarray(head["scaler_mean"])) / np.asarray(head["scaler_scale"])
    logits = np.asarray(head["coef"]) @ z + np.asarray(head["intercept"])
    return IDX[LABELS[int(np.argmax(logits))]]


def main():
    test = load_jsonl("test-expanded-features-full.jsonl")
    dev = load_jsonl("dev-features.jsonl")
    orig = load_jsonl("train-features.jsonl")
    extra = load_jsonl("train-extra-features.jsonl")
    srcs = [{f"{(r['dataset'])}|{r['source']}" for r in rows} for rows in (orig, dev, extra)]
    test_src = {f"{r['dataset']}|{r['source']}" for r in test}

    clean = [r for r in test
             if f"{r['dataset']}|{r['source']}" not in srcs[0]
             and f"{r['dataset']}|{r['source']}" not in srcs[1]
             and f"{r['dataset']}|{r['source']}" not in srcs[2]
             and r["condition"] == "complete"]   # one row per clip

    z = np.load(HH / "qwen-hidden-test-expanded.npz", allow_pickle=True)
    hidden = {u: h.astype(np.float64) for u, h in zip(z["ids"].tolist(), z["hidden"])}
    hh1 = json.loads((HH / "qwen-hidden-head.json").read_text(encoding="utf-8"))
    hh2 = json.loads((HH / "qwen-hidden-head-v2.json").read_text(encoding="utf-8"))

    clips = []
    for r in clean:
        uid = f"{r['dataset']}|{r['id']}"
        if uid not in hidden:
            continue
        feats = {k: np.asarray(v, dtype=np.float64)
                 for k, v in (r.get("baseline", {}).get("head_features") or {}).items()}
        raw = r.get("baseline", {}).get("scores")
        if not raw:
            continue
        tot = sum(raw.values())
        q = {lb: raw.get(lb, 0.0) / tot for lb in LABELS}
        lm_s = predict_head(feats, DEPLOYED)["scores"]
        e0 = {lb: 0.5 * lm_s[lb] + 0.5 * q[lb] for lb in LABELS}
        clips.append({
            "ds": r["dataset"], "truth": IDX[r["truth"]],
            "LM": IDX[max(lm_s, key=lm_s.get)],
            "Qwen": IDX[max(q, key=q.get)],
            "E0": IDX[max(e0, key=e0.get)],
            "HH-v1": predict_hh(hidden[uid], hh1),
            "HH-v2": predict_hh(hidden[uid], hh2),
        })
    print(f"clean clips scored: {len(clips)} "
          f"(chsims {sum(1 for c in clips if c['ds']=='chsims')}, "
          f"cmma {sum(1 for c in clips if c['ds']=='cmma')})")

    systems = ["HH-v1", "HH-v2", "LM", "Qwen", "E0"]
    truth = [c["truth"] for c in clips]
    print(f"\n{'system':<8} {'MF1':>8} {'acc':>8}")
    point = {}
    for s in systems:
        pred = [c[s] for c in clips]
        point[s] = macro_f1(truth, pred)
        print(f"{s:<8} {point[s]:>8.4f} {np.mean([t == p for t, p in zip(truth, pred)]):>8.4f}")

    rng = np.random.default_rng(SEED)
    n = len(clips)
    diffs = {("HH-v1", o): [] for o in ("E0", "LM", "Qwen")}
    for _ in range(DRAWS):
        idx = rng.integers(0, n, n)
        t = [truth[i] for i in idx]
        base = macro_f1(t, [clips[i]["HH-v1"] for i in idx])
        for o in ("E0", "LM", "Qwen"):
            diffs[("HH-v1", o)].append(base - macro_f1(t, [clips[i][o] for i in idx]))

    print(f"\nPaired bootstrap, HH-v1 minus baseline ({DRAWS} draws, resampled by clip)")
    out = {"n_clips": n, "point": point, "diffs": {}}
    for (a, o), d in diffs.items():
        lo, hi = np.percentile(d, [2.5, 97.5])
        frac = float(np.mean(np.array(d) > 0))
        print(f"  {a} vs {o:<5} mean {np.mean(d):+.4f}  95% [{lo:+.4f}, {hi:+.4f}]  "
              f"P(HH better)={frac:.3f}")
        out["diffs"][f"{a}_vs_{o}"] = {"mean": float(np.mean(d)),
                                       "lo": float(lo), "hi": float(hi),
                                       "prob_better": frac}

    p = ROOT / "docs/results/hidden-head-clean-bootstrap.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved: {p}")


if __name__ == "__main__":
    main()
