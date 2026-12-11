"""Complete the legacy-teacher head-to-head on the expanded 400-row test.

`legacy-fusion/teacher-test.jsonl` only covers the 60 clips that the resident
legacy Omni teacher was originally run on.  The expanded test adds 40 CH-SIMS
clips without legacy scores, so E0 and the legacy fusion could only be compared
on 240 of 400 rows.  This script runs the same `LegacyTeacher` on the missing
rows and appends a resumable supplement.

The teacher is run exactly as in `legacy-fusion/experiment.py`: the supplied
transcript is the row transcript (SenseVoice output from the expanded-test
preparation), and `no_text` passes None.  Withheld evidence is validated per
condition.

Run from the project root:
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_complete_legacy_head_to_head.py
    .runtime/chsims-teacher/venv/Scripts/python.exe scripts/_complete_legacy_head_to_head.py --limit 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
RELEASE = RUNTIME / "publish/qwen-review-guard-release"
STUDY = RUNTIME / "light-mer-stage2/frozen-head-study"
FUSION = STUDY / "legacy-fusion"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RELEASE))

FIELDS = ("dataset", "split", "id", "source", "condition", "truth", "sha256")
CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
WITHHELD = {"complete": None, "no_visual": "visual", "no_audio": "audio", "no_text": "text"}
SUPPLEMENT = FUSION / "teacher-expanded-supplement.jsonl"


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8-sig") if line.strip()]


def key(row):
    return (row["dataset"], row["id"], row["condition"])


def normalize(result):
    return {"status": result["status"], "label": result["label"],
            "scores": result["scores"], "used_modalities": list(result["used_modalities"])}


def evidence_checks(row, result):
    if result["status"] not in {"ok", "insufficient_evidence"}:
        raise RuntimeError(f"Legacy teacher failed on {key(row)}: {result.get('error')}")
    used = set(result["used_modalities"])
    withheld = WITHHELD[row["condition"]]
    if withheld and withheld in used:
        raise ValueError(f"Withheld evidence leaked into {key(row)}: {sorted(used)}")
    if not used <= {"text", "audio", "visual"}:
        raise ValueError(f"Unexpected evidence for {key(row)}: {sorted(used)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    rows = [row for row in read_jsonl(STUDY / "test-expanded.jsonl")
            if row["condition"] in CONDITIONS]
    existing = {key(row) for row in read_jsonl(FUSION / "teacher-test.jsonl")}
    done = {key(row) for row in read_jsonl(SUPPLEMENT)}
    pending = [row for row in rows if key(row) not in existing and key(row) not in done]
    pending.sort(key=lambda row: (row["dataset"], row["id"], CONDITIONS.index(row["condition"])))
    print(f"expanded rows {len(rows)} | legacy existing {len(existing)} | "
          f"supplement {len(done)} | pending {len(pending)}", flush=True)
    if args.limit is not None:
        pending = pending[:args.limit]
    if not pending:
        return

    from scripts.light_mer_legacy_teacher import LegacyTeacher

    teacher = LegacyTeacher(runtime=RUNTIME / "chsims-teacher", models=ROOT / "models",
                            use_semantic_embeddings=False)
    cache = {}
    for index, row in enumerate(pending, 1):
        media = Path(row["media"])
        if not media.is_file():
            raise FileNotFoundError(media)
        transcript = None if row["condition"] == "no_text" else (row.get("transcript") or "")
        started = perf_counter()
        result = teacher.predict_media(media, row["condition"], transcript=transcript, cache=cache)
        wall = perf_counter() - started
        evidence_checks(row, result)
        record = {**{field: row[field] for field in FIELDS},
                  "legacy": normalize(result),
                  "batch_wall_s": wall,
                  "timing": result.get("timing", {})}
        with SUPPLEMENT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{index}/{len(pending)} {key(row)} status={result['status']} "
              f"label={result['label']} used={sorted(result['used_modalities'])} "
              f"{wall:.2f}s", flush=True)


if __name__ == "__main__":
    main()
