"""Decisive check: baselines vs gate on the out-of-fold tuning pool, per condition.

Also caches the OOF scores so later analysis need not refit.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import _eval_conditional_fusion as E

CACHE = E.STUDY / "oof-lm-scores.npz"
tune_rows = E.tune_rows
print(f"tuning pool: {len(tune_rows)} rows", flush=True)

if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    oof = {tuple(k): v for k, v in zip(z["keys"].tolist(), z["scores"].tolist())}
    print(f"loaded cached OOF scores: {len(oof)}")
else:
    print("computing OOF (5 folds) ...", flush=True)
    oof, _ = E.oof_scores(tune_rows)
    np.savez(CACHE,
             keys=np.array([list(k) for k in oof], dtype=object),
             scores=np.array(list(oof.values()), dtype=object))
    print(f"cached OOF scores: {CACHE}")

for r in tune_rows:
    r["plm"] = oof[(r["dataset"], r["id"], r["condition"])]
    r["sup"] = E.block_support(r["features"], E.DEPLOYED)

SYS = dict(E.BASE)
SYS[f"gated:{E.g_best}={E.p_best}"] = E.make_gate(E.GATES[E.g_best][0], E.p_best)

cells = [f"{ds}/{c}" for ds in ("chsims", "cmma") for c in E.CONDS]
hdr = ["system"] + [f"{ds[:3]}/{c[:6]}" for ds in ("chsims", "cmma") for c in E.CONDS] + \
      ["chsims", "cmma", "overall"]
print(f"\n=== tuning pool, out-of-fold ({len(tune_rows)} rows) — Macro-F1 ===")
print(" | ".join(f"{h:<15}" for h in hdr))
print("-" * 135)
res = {}
for name, sc in SYS.items():
    per = E.run(tune_rows, sc)
    m, means = E.summarise(per)
    res[name] = {"cells": m, "means": means}
    vals = [f"{m[c]['macro_f1']:.3f}" for c in cells]
    vals += [f"{means[ds]['macro_f1']:.3f}" for ds in ("chsims", "cmma")]
    vals.append(f"{means['all']['macro_f1']:.3f}")
    print(" | ".join([f"{name:<15}"] + [f"{v:>15}" for v in vals]))

gates = {k: v["means"]["all"]["macro_f1"] for k, v in res.items() if k.startswith("gated")}
bases = {k: v["means"]["all"]["macro_f1"] for k, v in res.items() if not k.startswith("gated")}
bg, bb = max(gates.values()), max(bases.items(), key=lambda kv: kv[1])
print("-" * 135)
print(f"best gate     : {max(gates, key=gates.get)}  {bg:.4f}")
print(f"best baseline : {bb[0]}  {bb[1]:.4f}")
print(f"gate advantage: {bg - bb[1]:+.4f}")

out = {"oof": res, "best_gate": {max(gates, key=gates.get): bg},
       "best_baseline": {bb[0]: bb[1]}, "gate_advantage": bg - bb[1]}
p = ROOT / "docs/results/conditional-fusion-oof-baselines.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float) + "\n", encoding="utf-8")
print(f"\nSaved: {p}")
