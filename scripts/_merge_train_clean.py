"""Merge train-features + train-extra-features (excluding dev source overlap) -> train-merged-clean.jsonl."""
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"

def load_rows(path):
    rows = []
    seen = set()
    for line in open(path, encoding='utf-8-sig'):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["dataset"], r["id"], r["condition"])
        if k not in seen:
            seen.add(k)
            rows.append(r)
    return rows

dev   = load_rows(STUDY / "dev-features.jsonl")
train = load_rows(STUDY / "train-features.jsonl")
extra = load_rows(STUDY / "train-extra-features.jsonl")

dev_sources = {(r["dataset"], r["source"]) for r in dev}
print(f"Dev sources: {len(dev_sources)}")

# filter extra to exclude dev source overlap
extra_clean = [r for r in extra if (r["dataset"], r["source"]) not in dev_sources]
print(f"Extra: {len(extra)} rows total, {len(extra_clean)} rows after filtering dev-overlap")

merged = train + extra_clean
print(f"Merged: {len(merged)} rows ({len(merged)//4} clips expected)")

datasets = Counter(r["dataset"] for r in merged)
conds    = Counter(r["condition"] for r in merged)
print(f"Datasets: {dict(datasets)}")
print(f"Conditions: {dict(conds)}")

out = STUDY / "train-merged-clean.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in merged:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"Written: {out}")
