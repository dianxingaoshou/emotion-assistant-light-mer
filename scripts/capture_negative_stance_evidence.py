"""Capture the pinned local negative-evidence probe on fixed no-audio transcripts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from emotion_assistant import negative_stance_guard, stance_review
from scripts.benchmark_wemm_light_mer import atomic_json, cache_lock, hash_file, json_hash
from scripts.capture_light_mer_modal_contribution import append_index, original_reference, text_hash
from scripts.capture_stance_semantics import resume, select
from scripts.evaluate_modal_contribution import MEDIA_ID


def run(args):
    selected = select(args.roster, None)
    files = (*args.roster, Path(stance_review.__file__), Path(negative_stance_guard.__file__), Path(__file__))
    plan = {"model": stance_review.MODEL, "digest": stance_review.MODEL_DIGEST,
            "probe_version": negative_stance_guard.VERSION,
            "files": {str(path.resolve()): hash_file(path) for path in files}}
    receipt = {"run_id": json_hash(plan), "plan": plan}
    identity_path = args.output.with_suffix(args.output.suffix + ".identity.json")
    with cache_lock(args.output):
        if identity_path.exists():
            if json.loads(identity_path.read_bytes()) != receipt:
                raise ValueError("Negative evidence source, transcript roster, or model changed")
        elif args.output.exists():
            raise ValueError("Negative evidence checkpoint lacks a model and transcript receipt")
        else:
            atomic_json(identity_path, receipt)
        completed = resume(args.output, selected, receipt["run_id"])
        remaining = [item for key, item in selected.items() if key not in completed]
        print(f"Negative stance transcripts {len(completed)}/{len(selected)}", flush=True)
        if not remaining:
            return
        stance_review.verify_checkpoint()
        start = perf_counter()
        try:
            for number, row in enumerate(remaining, 1):
                transcript = original_reference(row)
                evidence = negative_stance_guard.capture_evidence(transcript)
                if evidence["status"] == "service_error":
                    evidence = negative_stance_guard.capture_evidence(transcript)
                    if evidence["status"] == "service_error":
                        raise RuntimeError(f"Local model unavailable; resume after {len(completed) + number - 1} transcripts")
                append_index(args.output, {**{key: row[key] for key in MEDIA_ID}, "condition": "no_audio",
                                           "reference_sha256": text_hash(transcript), "evidence": evidence,
                                           "run_id": receipt["run_id"]})
                if number == 1 or number % 8 == 0 or number == len(remaining):
                    print(f"Negative stance transcripts {len(completed) + number}/{len(selected)}; "
                          f"{(perf_counter() - start) / number:.1f} s/clip", flush=True)
        finally:
            if not args.keep_resident:
                stance_review.release_checkpoint()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-resident", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
