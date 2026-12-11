"""Step 1: Merge train-features.jsonl + train-extra-features.jsonl -> train-merged.jsonl"""
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
STUDY = ROOT / ".runtime/light-mer-stage2/frozen-head-study"

seen = set()
merged = []
for fname in ["train-features.jsonl", "train-extra-features.jsonl"]:
    path = STUDY / fname
    if not path.exists():
        print(f"Missing: {fname}")
        continue
    n = 0
    for line in open(path, encoding="utf-8-sig"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (r["dataset"], r["id"], r["condition"])
        if k in seen:
            continue
        seen.add(k)
        merged.append(r)
        n += 1
    print(f"{fname}: {n} rows")

print(f"Total unique rows: {len(merged)}")
ds = Counter(r["dataset"] for r in merged)
labels = Counter(r["truth"] for r in merged if r.get("condition") == "complete")
print(f"Datasets: {dict(ds)}")
print(f"Complete-condition labels: {dict(labels)}")

out = STUDY / "train-merged.jsonl"
with open(out, "w", encoding="utf-8") as f:
    for r in merged:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"Written: {out}")
