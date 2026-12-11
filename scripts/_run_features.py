"""Wrapper to run frozen-head-study/run.py with correct sys.path."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / ".runtime" / "light-mer-stage2" / "frozen-head-study"

# Inject paths that run.py needs
sys.path.insert(0, str(ROOT))
for p in [
    STUDY.parent / "limited-review-study" / "threshold-study",
    STUDY.parent / "cloud-chsims-v2",
    STUDY.parent,
    ROOT / ".runtime" / "publish" / "qwen-review-guard-release",
]:
    sys.path.insert(0, str(p))

import os
os.environ["EMOTION_ASSISTANT_STATE_ROOT"] = str(ROOT / ".runtime")

# Patch __file__ and __name__ then exec run.py
run_src = (STUDY / "run.py").read_text(encoding="utf-8")
g = {"__file__": str(STUDY / "run.py"), "__name__": "__main__"}
exec(compile(run_src, str(STUDY / "run.py"), "exec"), g)
