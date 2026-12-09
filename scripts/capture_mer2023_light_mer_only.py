"""Run frozen Light-MER Stage 2 alone on the four saved MER2023 raw-media conditions."""

from __future__ import annotations

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.capture_light_mer_modal_contribution import (
    DEFAULT_ASSETS, FIELDS, NATIVE_MASKS, append_index, atomic_json, cache_lock, checked_media,
    clip_key, configure_worker, hash_file, json_hash, protocol, text_hash,
)
from scripts.capture_mer2023_guarded_benchmark import frozen_baseline, roster_clips
from scripts.evaluate_modal_contribution import rows, write_atomic


SCHEMA = "mer2023-light-mer-only-v1"


def archived_rows(path, clips):
    expected = {(*key, mask): entry for key, clip in clips.items() for mask, entry in clip.items()}
    actual = {}
    for row in rows(path):
        key = (*clip_key(row), row["condition"])
        if key in actual or key not in expected or any(row[field] != expected[key][field] for field in FIELDS):
            raise ValueError(f"Prior Light-MER reference does not match the frozen MER2023 case: {key}")
        reference = frozen_baseline.normalized_reference(expected[key])
        if row["reference_sha256"] != text_hash(reference):
            raise ValueError(f"Prior fixed reference transcript changed: {key}")
        frozen_baseline.verify_prediction(row, row["light"], "prior original Light-MER archive")
        actual[key] = row
    if actual.keys() != expected.keys():
        raise ValueError("Prior original Light-MER archive lacks one or more frozen cases")
    return actual


def parity(current, reference):
    left, right = current["light"], reference["light"]
    a, b = left["scores"], right["scores"]
    if a is None or b is None:
        delta = 0.0 if a is b else None
    else:
        delta = max(abs(a[key] - b[key]) for key in a) if a.keys() == b.keys() else None
    return {
        "status_equal": left["status"] == right["status"],
        "label_equal": left["label"] == right["label"],
        "modalities_equal": set(left["used_modalities"]) == set(right["used_modalities"]),
        "transcript_equal": current["transcript_sha256"] == reference["transcript_sha256"],
        "max_score_delta": delta,
    }


def predict(media, row, worker, args, scratch, prepared_cache):
    from scripts.desktop_light_mer_runtime import infer_media

    options = frozen_baseline.common_options(row, scratch)
    result = infer_media(media, assets=args.assets, device=args.device, session=worker,
                         prepared_cache=prepared_cache, **options)
    frozen_baseline.checked_result(row, result)
    if result["route"] != "light_mer_only" or "head_features" in result or "head_prediction" in result:
        raise ValueError(f"Unexpected inference route for {clip_key(row)} / {row['condition']}")
    reference = frozen_baseline.normalized_reference(row)
    text = result.get("transcript") or ""
    condition = row["condition"]
    if (condition == "no_audio" and text != reference) or (condition == "no_text" and text):
        raise ValueError(f"Standalone Light-MER did not preserve the fixed transcript mask: {clip_key(row)} / {condition}")
    return {**{field: row[field] for field in FIELDS}, "condition": condition,
            "light": frozen_baseline.normalize(result), "reference_sha256": text_hash(reference),
            "transcript_sha256": text_hash(text), "transcription": result["transcription"],
            "timing": result["timing"]}


def capture_clip(media, clip, worker, args, scratch, archive, independent):
    cache = {}
    started = perf_counter()
    captured = {mask: predict(media, clip[mask], worker, args, scratch, cache) for mask in NATIVE_MASKS}
    timing = {"total_s": perf_counter() - started, "independent_masks_verified": 0}
    for mask, row in captured.items():
        row["archived_light_parity"] = parity(row, archive[(*clip_key(row), mask)])
        if independent:
            fresh = predict(media, clip[mask], worker, args, scratch, {})
            comparison = parity(row, fresh)
            delta = comparison.pop("max_score_delta")
            if not all(comparison.values()) or delta is None or not isclose(delta, 0.0, abs_tol=1e-6):
                raise ValueError(f"Reused preparation differs from an independent view: {clip_key(row)} / {mask}")
            timing["independent_masks_verified"] += 1
    return captured, timing


def load_checkpoint(path, clips, run_id, *, repair=False):
    if not path.exists():
        return {}, False
    result, offset = {}, 0
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            if repair:
                with path.open("r+b") as stream:
                    stream.truncate(offset)
            return result, True
        offset += len(line)
        item = json.loads(line)
        key = clip_key(item)
        if key not in clips or key in result or item["run_id"] != run_id or set(item["predictions"]) != set(NATIVE_MASKS):
            raise ValueError(f"Unexpected original or protocol in standalone Light-MER checkpoint: {key}")
        for mask, row in item["predictions"].items():
            expected = clips[key][mask]
            if row["condition"] != mask or any(row[field] != expected[field] for field in FIELDS):
                raise ValueError(f"Checkpoint identity changed: {key} / {mask}")
        result[key] = item
    return result, False


def export(path, completed, run_id):
    write_atomic(path, ({**entry, "run_id": run_id} for item in completed.values()
                        for entry in item["predictions"].values()), lines=True)


def run(args):
    clips = roster_clips(args.roster)
    if len(clips) != 411:
        raise ValueError("Standalone Light-MER run requires the same complete 411-original MER2023 roster")
    archive = archived_rows(args.old_baseline, clips)
    args.mode, args.share_native_preparation, args.verify_native = "native", True, args.verify_independent
    definition = protocol(args, args.roster.resolve())["protocol"]
    definition.pop("features")
    definition.pop("feature_width")
    definition.update(artifact_schema=SCHEMA, route="light_mer_only", head_classifier=False, legacy_teacher=False,
                      qwen_review=False, old_baseline=str(args.old_baseline.resolve()),
                      timing_protocol="resident Stage 2 and ASR with same-clip preprocessing reuse; per-condition times are marginal")
    deps = (Path(__file__), args.old_baseline, Path(roster_clips.__code__.co_filename),
            Path(frozen_baseline.__file__), Path(frozen_baseline.common_options.__code__.co_filename))
    definition["files"].update({str(file.resolve()): hash_file(file) for file in deps})
    run_id = json_hash(definition)
    receipt = {"id": run_id, "protocol": definition}
    index, identity, output = (args.output / name for name in ("index.jsonl", "identity.json", "predictions.jsonl"))

    def check_receipt():
        if identity.exists():
            if json.loads(identity.read_bytes()) != receipt:
                raise ValueError("Existing checkpoint does not match the frozen standalone Light-MER protocol")
        elif index.exists() or output.exists():
            raise ValueError("Standalone Light-MER checkpoint is missing its protocol receipt")

    if args.preflight:
        check_receipt()
        completed, torn = load_checkpoint(index, clips, run_id)
        pending = [clip for key, clip in clips.items() if key not in completed][:args.limit]
        for clip in pending:
            checked_media(clip)
        print(json.dumps({"run_id": run_id, "originals": len(clips), "completed": len(completed),
                          "verified": len(pending), "incomplete_index_line": torn}), flush=True)
        return

    with cache_lock(index):
        check_receipt()
        if not identity.exists():
            atomic_json(identity, receipt)
        completed, torn = load_checkpoint(index, clips, run_id, repair=True)
        if torn:
            print("Discarded the incomplete final checkpoint line and will regenerate its original.", flush=True)
        pending = [clip for key, clip in clips.items() if key not in completed][:args.limit]
        print(f"MER2023 standalone Light-MER {len(completed)}/{len(clips)}; {len(pending)} originals scheduled", flush=True)
        if pending:
            configure_worker()
            from scripts.desktop_light_mer_runtime import WorkerSession

            worker, elapsed = WorkerSession("parallel"), []
            with TemporaryDirectory(prefix="mer2023-light-mer-only-", dir=args.output) as temporary:
                scratch = Path(temporary) / "reference.txt"
                for number, clip in enumerate(pending, 1):
                    started = perf_counter()
                    media, first = checked_media(clip), clip["complete"]
                    predicted, timing = capture_clip(media, clip, worker, args, scratch, archive,
                                                     independent=len(completed) < args.verify_independent)
                    item = {**{field: first[field] for field in FIELDS}, "run_id": run_id,
                            "predictions": predicted, "capture_timing": timing}
                    append_index(index, item)
                    completed[clip_key(first)] = item
                    elapsed.append(perf_counter() - started)
                    if number == 1 or number % 12 == 0 or number == len(pending):
                        recent = mean(elapsed[-16:])
                        print(f"MER2023 standalone Light-MER {len(completed)}/{len(clips)}; {recent:.2f} s/clip recently; "
                              f"scheduled ETA {(len(pending) - number) * recent:.0f} s", flush=True)
        export(output, completed, run_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--old-baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Maximum additional originals in this invocation")
    parser.add_argument("--verify-independent", type=int, default=2,
                        help="Verify the shared preprocessing result with four independent calls for the first N originals")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.verify_independent < 0:
        parser.error("Provide a positive clip limit and a non-negative independent check count")
    args.output = args.output.resolve()
    run(args)


if __name__ == "__main__":
    main()
