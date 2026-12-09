"""Capture the frozen stance and negative cue evidence on MER2023's fixed transcripts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from emotion_assistant import negative_stance_guard, stance_review
from scripts.benchmark_wemm_light_mer import atomic_json, cache_lock, hash_file, json_hash
from scripts.capture_light_mer_modal_contribution import append_index, original_reference, text_hash
from scripts.capture_stance_semantics import resume
from scripts.evaluate_modal_contribution import MEDIA_ID, identity, rows


def select(path):
    originals = {}
    for row in rows(path):
        if row["condition"] != "no_audio":
            continue
        key = identity(row)
        if row["dataset"] != "mer2023" or row["split"] != "test" or key in originals:
            raise ValueError(f"Invalid MER2023 transcript roster row: {key}")
        if hash_file(Path(row["media"])) != row["sha256"]:
            raise ValueError(f"MER2023 media changed: {key}")
        originals[key] = row
    if len(originals) != 411 or len({row["sha256"] for row in originals.values()}) != 411:
        raise ValueError("Expected the full 411 distinct MER2023 Test1 original clips")
    return originals


def capture(path, originals, plan, field, infer):
    receipt = {"run_id": json_hash(plan), "plan": plan}
    identity_file = path.with_suffix(path.suffix + ".identity.json")
    with cache_lock(path):
        if identity_file.exists():
            if json.loads(identity_file.read_bytes()) != receipt:
                raise ValueError(f"Cannot resume after model, code or original roster changed: {path}")
        elif path.exists():
            raise ValueError(f"Missing MER2023 evidence capture receipt: {path}")
        else:
            atomic_json(identity_file, receipt)
        completed = resume(path, originals, receipt["run_id"])
        pending = [item for key, item in originals.items() if key not in completed]
        done = len(completed)
        print(f"{field}: {done}/{len(originals)} originals", flush=True)
        started = perf_counter()
        for number, item in enumerate(pending, 1):
            transcript = original_reference(item)
            evidence = infer(transcript) if transcript else {"status": "no_usable_text"}
            if evidence["status"] == "service_error":
                evidence = infer(transcript)
                if evidence["status"] == "service_error":
                    raise RuntimeError(f"Local Qwen model unavailable; resume from {identity(item)}")
            append_index(path, {**{key: item[key] for key in MEDIA_ID}, "condition": "no_audio",
                                "reference_sha256": text_hash(transcript), field: evidence,
                                "run_id": receipt["run_id"]})
            if number == 1 or number % 24 == 0 or number == len(pending):
                print(f"{field}: {done + number}/{len(originals)} originals; "
                      f"{(perf_counter() - started) / number:.2f} s/clip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    originals = select(args.roster)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = (args.roster, Path(__file__), Path(stance_review.__file__), Path(negative_stance_guard.__file__))
    base_plan = {"model": stance_review.MODEL, "digest": stance_review.MODEL_DIGEST, "dataset": "mer2023",
                 "files": {str(path.resolve()): hash_file(path) for path in paths}}
    stance_review.verify_checkpoint()
    try:
        capture(args.output / "negative-evidence.jsonl", originals,
                {**base_plan, "probe_version": negative_stance_guard.VERSION},
                "evidence", negative_stance_guard.capture_evidence)
        capture(args.output / "semantics.jsonl", originals,
                {**base_plan, "version": stance_review.VERSION}, "semantics", stance_review.capture_semantics)
    finally:
        stance_review.release_checkpoint()


if __name__ == "__main__":
    main()
