"""Record grounded local Qwen stance judgments for fixed no-audio transcripts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from emotion_assistant import stance_review
from scripts.benchmark_wemm_light_mer import atomic_json, cache_lock, hash_file, json_hash
from scripts.capture_light_mer_modal_contribution import append_index, original_reference, text_hash
from scripts.evaluate_modal_contribution import MEDIA_ID, identity, rows


def select(paths, dataset):
    chosen = {}
    for path in paths:
        for row in rows(path):
            if row["condition"] != "no_audio" or (dataset and row["dataset"] != dataset):
                continue
            spot = identity(row)
            if spot in chosen or not original_reference(row):
                raise ValueError(f"Missing or repeated fixed transcript: {spot}")
            media = Path(row["media"])
            if hash_file(media) != row["sha256"]:
                raise ValueError(f"Original media changed: {spot}")
            chosen[spot] = row
    if not chosen or len({row["sha256"] for row in chosen.values()}) != len(chosen):
        raise ValueError("Empty transcript roster or repeated original media")
    return chosen


def resume(path, expected, run_id):
    result = {}
    if not path.exists():
        return result
    with path.open("r+b") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.seek(-len(line), 1)
                stream.truncate()
                break
            record = json.loads(line)
            key = identity(record)
            old = expected.get(key)
            if (old is None or key in result or record["run_id"] != run_id
                    or any(record[field] != old[field] for field in MEDIA_ID)
                    or record["reference_sha256"] != text_hash(original_reference(old))):
                raise ValueError(f"Resumed stance judgment differs from the frozen roster: {key}")
            result[key] = record
    return result


def run(args):
    selected = select(args.roster, args.dataset)
    plan = {"model": stance_review.MODEL, "digest": stance_review.MODEL_DIGEST,
            "version": stance_review.VERSION, "dataset": args.dataset,
            "files": {str(path.resolve()): hash_file(path) for path in
                      (*args.roster, Path(stance_review.__file__), Path(__file__))}}
    receipt = {"run_id": json_hash(plan), "plan": plan}
    identity_path = args.output.with_suffix(args.output.suffix + ".identity.json")
    with cache_lock(args.output):
        if identity_path.exists():
            if json.loads(identity_path.read_bytes()) != receipt:
                raise ValueError("Cannot resume after source, model or stance prompt changed")
        elif args.output.exists():
            raise ValueError("The stance checkpoint has no identity receipt")
        else:
            atomic_json(identity_path, receipt)
        complete = resume(args.output, selected, receipt["run_id"])
        full = len(selected)
        print(f"Stance transcripts {len(complete)}/{full}", flush=True)
        if len(complete) == full:
            return
        stance_review.verify_checkpoint()
        start = perf_counter()
        try:
            for number, (key, entry) in enumerate(((key, value) for key, value in selected.items() if key not in complete), 1):
                text = original_reference(entry)
                response = stance_review.capture_semantics(text)
                if response["status"] == "service_error":
                    response = stance_review.capture_semantics(text)
                    if response["status"] == "service_error":
                        raise RuntimeError(f"Repeated local model error; resume from this transcript: {key}")
                append_index(args.output, {**{name: entry[name] for name in MEDIA_ID}, "condition": "no_audio",
                                           "reference_sha256": text_hash(text), "semantics": response,
                                           "run_id": receipt["run_id"]})
                if number == 1 or number % 8 == 0 or len(complete) + number == full:
                    print(f"Stance transcripts {len(complete) + number}/{full}; {(perf_counter() - start) / number:.1f} s/clip",
                          flush=True)
        finally:
            if not args.keep_resident:
                stance_review.release_checkpoint()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, action="append", required=True)
    parser.add_argument("--dataset", choices=("cmma", "chsims"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-resident", action="store_true", help="Keep the same weights warm for a following capture")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
