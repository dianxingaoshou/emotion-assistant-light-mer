"""How much room is there for any decision-layer collaboration between Light-MER and Qwen?

Every fusion scheme tried so far (weights, gates, routing, specialised heads) operates on
the two probability vectors. Whatever rule you invent, it can only re-route a decision
between the two experts. So two quantities bound it:

    oracle   = accuracy if, whenever the two disagree, we always pick the right one
    E0       = what the fixed average actually gets
    headroom = oracle - E0   <- the entire budget of decision-layer collaboration

Also reports the joint correctness table and the phi correlation of the two error
vectors, which is what decides whether E0 gains anything at all over its components.

Run:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_collaboration_headroom.py
"""
import json, sys
from pathlib import Path
from collections import Counter
from math import comb as C

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/publish/qwen-review-guard-release"))

import _train_lm_head_v2 as T
from emotion_assistant.light_mer_head import LABELS

STUDY = T.STUDY
CONDS = ("complete", "no_audio", "no_text", "no_visual")
IDX = {lb: i for i, lb in enumerate(LABELS)}
UNIFORM = {lb: 1 / 3 for lb in LABELS}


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
        raw = r.get("baseline", {}).get("scores")
        tot = sum(raw.values()) if raw else 0.0
        r["pq"] = ({lb: float(raw.get(lb, 0.0)) / tot for lb in LABELS}
                   if raw and tot > 1e-12 else None)
        rows.append(r)
    return rows


test_rows = load_rows("test-expanded-features-full.jsonl")
dev_rows = load_rows("dev-features.jsonl")
orig_rows = load_rows("train-features.jsonl")
test_src = {(r["dataset"], r["source"]) for r in test_rows}
dev_src = {(r["dataset"], r["source"]) for r in dev_rows}
pool = [r for r in orig_rows
        if (r["dataset"], r["source"]) not in test_src
        and (r["dataset"], r["source"]) not in dev_src]

z = np.load(STUDY / "oof-lm-scores.npz", allow_pickle=True)
oof = {tuple(k): v for k, v in zip(z["keys"].tolist(), z["scores"].tolist())}
for r in pool:
    r["plm"] = oof[(r["dataset"], r["id"], r["condition"])]

print(f"pool rows: {len(pool)}\n")
print(f"{'cell':<11}{'n':>5}{'both':>7}{'LMonly':>8}{'Qonly':>7}{'both✗':>7}"
      f"{'E0':>8}{'oracle':>8}{'room':>7}{'phi':>8}")
print("-" * 76)

overall = {}
for cond in CONDS + ("ALL",):
    sub = pool if cond == "ALL" else [r for r in pool if r["condition"] == cond]
    both = lm_only = q_only = neither = 0
    e0_correct = 0
    e_lm, e_q = [], []
    for r in sub:
        t = IDX[r["truth"]]
        pl, pq = r["plm"], r["pq"] or UNIFORM
        il = IDX[max(pl, key=pl.get)]
        iq = IDX[max(pq, key=pq.get)]
        pe = IDX[max({lb: 0.5 * pl[lb] + 0.5 * pq[lb] for lb in LABELS},
                     key=lambda lb: 0.5 * pl[lb] + 0.5 * pq[lb])]
        if pe == t:
            e0_correct += 1
        ok_l, ok_q = il == t, iq == t
        e_lm.append(0 if ok_l else 1)
        e_q.append(0 if ok_q else 1)
        if ok_l and ok_q:
            both += 1
        elif ok_l:
            lm_only += 1
        elif ok_q:
            q_only += 1
        else:
            neither += 1
    n = len(sub)
    oracle = (both + lm_only + q_only) / n
    # phi coefficient of the two error vectors
    a = np.array(e_lm, dtype=float)
    b = np.array(e_q, dtype=float)
    phi = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    overall[cond] = {"n": n, "both": both, "lm_only": lm_only, "qwen_only": q_only,
                     "neither": neither, "e0": e0_correct / n, "oracle": oracle,
                     "room": oracle - e0_correct / n, "phi": phi}
    print(f"{cond:<11}{n:>5}{both:>7}{lm_only:>8}{q_only:>7}{neither:>7}"
          f"{e0_correct/n:>8.4f}{oracle:>8.4f}{oracle-e0_correct/n:>+7.4f}{phi:>8.3f}")

# how often do they actually disagree, and is E0 the majority vote?
print("\n=== disagreement structure (ALL rows) ===")
dis = [r for r in pool if IDX[max(r["plm"], key=r["plm"].get)]
       != IDX[max(r["pq"] or UNIFORM, key=(r["pq"] or UNIFORM).get)]]
print(f"  disagree on {len(dis)}/{len(pool)} rows ({len(dis)/len(pool):.1%})")
win_lm = sum(1 for r in dis if IDX[max(r["plm"], key=r["plm"].get)] == IDX[r["truth"]])
win_q = sum(1 for r in dis
            if IDX[max(r["pq"] or UNIFORM, key=(r["pq"] or UNIFORM).get)] == IDX[r["truth"]])
both_wrong = len(dis) - win_lm - win_q
print(f"  within disagreement: LM right {win_lm}, Qwen right {win_q}, "
      f"neither {both_wrong}")
agree = len(pool) - len(dis)
agree_wrong = overall["ALL"]["neither"] - both_wrong
print(f"  agree on {agree} rows, of which {agree_wrong} are wrong for both")
print(f"  -> at-least-one-correct ceiling {(agree-agree_wrong+win_lm+win_q)/len(pool):.4f} "
      f"vs E0 {overall['ALL']['e0']:.4f} "
      f"(room {overall['ALL']['room']:+.4f})")
print(f"  -> unreachable: {agree_wrong + both_wrong} rows "
      f"({(agree_wrong+both_wrong)/len(pool):.1%}) are wrong for both experts")

# can the disagreement be predicted? cheap diagnostic: does the margin predict who wins?
print("\n=== is the winner predictable from the two probability vectors? ===")
import _eval_nested_fusion as N  # reuse macro_f1 / acc only


def labelize(r, a):
    s = {lb: a * r["plm"][lb] + (1 - a) * (r["pq"] or UNIFORM)[lb] for lb in LABELS}
    return IDX[max(s, key=s.get)]


y = [IDX[r["truth"]] for r in pool]
for a in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
    p = [labelize(r, a) for r in pool]
    print(f"  alpha={a:<5} pool MF1={N.macro_f1(y, p):.4f}  acc={N.acc(y, p):.4f}")

p = ROOT / "docs/results/collaboration-headroom.json"
p.write_text(json.dumps(overall, ensure_ascii=False, indent=2, default=float) + "\n",
             encoding="utf-8")
print(f"\nSaved: {p}")
