"""直接调用 frozen-head-study/run.py 的 collect('test') 为 cmma 补齐 Light-MER 特征。"""
import sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"

# STATE_ROOT 必须在所有 emotion_assistant import 之前设置
os.environ["EMOTION_ASSISTANT_STATE_ROOT"] = str(ROOT)

for p in [
    ROOT,
    STUDY.parent / "limited-review-study" / "threshold-study",
    STUDY.parent / "cloud-chsims-v2",
    STUDY.parent,
    ROOT / ".runtime" / "publish" / "qwen-review-guard-release",
]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Load run.py as a module in its own namespace
# Clear any cached emotion_assistant modules so paths re-resolve with correct STATE_ROOT
for key in list(sys.modules):
    if any(key.startswith(p) for p in ("emotion_assistant", "scripts.desktop_light_mer")):
        del sys.modules[key]

import importlib.util
spec = importlib.util.spec_from_file_location("run", STUDY / "run.py")
run_mod = importlib.util.module_from_spec(spec)
run_mod.__file__ = str(STUDY / "run.py")
spec.loader.exec_module(run_mod)

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

print(f"test-features.jsonl 当前行数: ", end="")
existing = list((STUDY / "test-features.jsonl").open(encoding="utf-8-sig"))
print(len([l for l in existing if l.strip()]))

print("开始提取 test 集特征 ...")
run_mod.collect("test", args.limit)

rows_after = [l for l in (STUDY / "test-features.jsonl").open(encoding="utf-8-sig") if l.strip()]
print(f"完成，test-features.jsonl 现有 {len(rows_after)} 行")

import json
from collections import Counter
counts = Counter(
    (json.loads(l)["dataset"], json.loads(l)["condition"])
    for l in rows_after
)
for k, v in sorted(counts.items()):
    print(f"  {k[0]:10s} / {k[1]:12s}: {v}")
