"""Measure the pinned guarded incumbent on MER2023 originals under four masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.capture_light_mer_modal_contribution import (
    DEFAULT_ASSETS,
    FIELDS,
    LABELS,
    NATIVE_MASKS,
    PROJECT,
    append_index,
    atomic_json,
    cache_lock,
    checked_media,
    clip_key,
    configure_worker,
    hash_file,
    json_hash,
    protocol,
)
from scripts.capture_no_audio_disagreement_benchmark import (
    RUNTIME,
    baseline_views,
    capture_clip,
    frozen_baseline,
    verify_independent,
)
from scripts.evaluate_modal_contribution import rows


SCHEMA = "mer2023-guarded-one-per-clip-v1"


def roster_clips(path):
    clips, media_ids = {}, {}
    for row in rows(path):
        key = clip_key(row)
        mask = row["condition"]
        if (
            key[:2] != ("mer2023", "test")
            or mask not in NATIVE_MASKS
            or row["truth"] not in LABELS
            or not row["id"]
            or not row["source"]
            or not row["media"]
            or len(row["sha256"]) != 64
            or not isinstance(row["transcript"], str)
            or (mask != "no_audio" and frozen_baseline.normalized_reference(row))
        ):
            raise ValueError(f"Invalid MER2023 original or condition: {key} / {mask}")
        per_clip = clips.setdefault(key, {})
        if mask in per_clip or media_ids.setdefault(row["sha256"], key) != key:
            raise ValueError(f"Repeated original or condition: {key} / {mask}")
        per_clip[mask] = row
    if not clips:
        raise ValueError(f"No MER2023 originals in {path}")
    for key, masks in clips.items():
        if set(masks) != set(NATIVE_MASKS):
            raise ValueError(f"MER2023 original does not have all four conditions: {key}")
        first = masks["complete"]
        if any(any(row[field] != first[field] for field in (*FIELDS, "media")) for row in masks.values()):
            raise ValueError(f"MER2023 identity changes between conditions: {key}")
    return clips


def load_checkpoint(path, clips, identity, *, repair=False):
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
        row = json.loads(line)
        key = clip_key(row)
        if key in result or key not in clips or row["run_id"] != identity["id"]:
            raise ValueError(f"Unexpected raw checkpoint original: {key}")
        if any(row[field] != clips[key]["complete"][field] for field in FIELDS):
            raise ValueError(f"Checkpoint original has changed: {key}")
        if set(row["views"]) != set(NATIVE_MASKS) or set(row["guarded_baseline"]) != set(NATIVE_MASKS):
            raise ValueError(f"Incomplete condition set in checkpoint: {key}")
        for mask, baseline in row["guarded_baseline"].items():
            if baseline["condition"] != mask or any(baseline[field] != row[field] for field in FIELDS):
                raise ValueError(f"Checkpoint condition identity has changed: {key} / {mask}")
        result[key] = row
    return result, False


def run(args):
    clips = roster_clips(args.roster)
    head, fusion, _, old_files = frozen_baseline.original_heads()
    args.mode, args.share_native_preparation, args.verify_native = "native", True, 0
    args.independent_legacy = False
    definition = protocol(args, args.roster.resolve())["protocol"]
    definition.pop("features")
    definition.pop("feature_width")
    definition.update(artifact_schema=SCHEMA, verify_independent=args.verify_independent,
                      baseline_files=old_files,
                      empty_no_audio="A missing reference remains unavailable without audio-based ASR")
    joint = Path(__file__).with_name("capture_no_audio_disagreement_benchmark.py")
    definition["files"].update({str(file.resolve()): hash_file(file) for file in (joint, Path(__file__))})
    identity = {"id": json_hash(definition), "protocol": definition}
    index = args.output / "index.jsonl"
    receipt = args.output / "identity.json"
    baseline = args.output / "guarded-baseline.jsonl"
    masks = set(NATIVE_MASKS)

    if args.preflight:
        if receipt.exists() and json.loads(receipt.read_bytes()) != identity:
            raise ValueError("Existing checkpoint does not match the frozen MER2023 protocol")
        if index.exists() and not receipt.exists():
            raise ValueError("Existing checkpoint is missing its frozen MER2023 protocol")
        done, torn = load_checkpoint(index, clips, identity)
        pending = [clip for key, clip in clips.items() if key not in done][:args.limit]
        for clip in pending:
            checked_media(clip)
        print(json.dumps({"run_id": identity["id"], "clips": len(clips), "completed": len(done),
                          "verified": len(pending), "conditions": sorted(masks),
                          "incomplete_index_line": torn}, ensure_ascii=False), flush=True)
        return

    with cache_lock(index):
        if receipt.exists():
            if json.loads(receipt.read_bytes()) != identity:
                raise ValueError("Cannot resume after the MER2023 raw runner or model protocol changed")
        elif index.exists() or baseline.exists():
            raise ValueError("MER2023 checkpoint is missing its identity receipt")
        else:
            atomic_json(receipt, identity)
        done, torn = load_checkpoint(index, clips, identity, repair=True)
        if torn:
            print("Discarded a partial final checkpoint line and will regenerate the original.", flush=True)
        pending = [clip for key, clip in clips.items() if key not in done][:args.limit]
        print(f"MER2023 raw capture {len(done)}/{len(clips)}; {len(pending)} originals scheduled", flush=True)
        if baseline.exists() or not pending:
            baseline_views(baseline, done, masks, identity["id"])
        if not pending:
            return

        configure_worker()
        from scripts.desktop_light_mer_runtime import WorkerSession
        from scripts.light_mer_legacy_teacher import LegacyTeacher

        light = WorkerSession("parallel")
        old = LegacyTeacher(RUNTIME / "chsims-teacher", models=PROJECT / "models", use_semantic_embeddings=False)
        elapsed = []
        with TemporaryDirectory(prefix="mer2023-raw-", dir=args.output) as temporary:
            scratch = Path(temporary)
            for number, clip in enumerate(pending, 1):
                started = perf_counter()
                media, first = checked_media(clip), clip["complete"]
                views, _, timing, _, old_rows = capture_clip(media, clip, light, old, head, fusion,
                                                           args, scratch, masks)
                if len(done) < args.verify_independent:
                    timing["independent_masks_verified"] = verify_independent(media, clip, light, old, head,
                                                                             fusion, scratch, old_rows)
                transcript_audit = {mask: {key: view[key] for key in ("transcript_source", "transcript_status")}
                                    for mask, view in views.items()}
                item = {**{field: first[field] for field in FIELDS}, "run_id": identity["id"], "views": transcript_audit,
                        "guarded_baseline": old_rows, "capture_timing": timing}
                append_index(index, item)
                done[clip_key(first)] = item
                elapsed.append(perf_counter() - started)
                if number == 1 or number % 8 == 0 or number == len(pending):
                    recent = mean(elapsed[-16:])
                    print(f"MER2023 raw capture {len(done)}/{len(clips)}; {recent:.2f} s/clip recently; "
                          f"scheduled ETA {(len(pending) - number) * recent:.0f} s", flush=True)
        baseline_views(baseline, done, masks, identity["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Maximum additional originals in this invocation")
    parser.add_argument("--verify-independent", type=int, default=2,
                        help="Verify four masks against independent calls for the first N originals")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.verify_independent < 0:
        parser.error("Use a positive clip limit and non-negative parity count")
    args.output = args.output.resolve()
    run(args)


if __name__ == "__main__":
    main()
