"""Capture frozen Light-MER features and the guarded old teacher in one raw-media pass."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.capture_light_mer_modal_contribution import (
    DEFAULT_ASSETS,
    FIELDS,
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
    load_capture,
    load_roster,
    packed_features,
    protocol,
    store_features,
    text_hash,
    vault_name,
    view_record,
)
from scripts.evaluate_modal_contribution import write_atomic


RUNTIME = PROJECT / ".runtime"
sys.path.insert(0, str(RUNTIME / "wemm-video/order-expansion"))
import recover_guarded as frozen_baseline


def baseline_views(path, indexed_clips, conditions, run_id):
    def records():
        for item in indexed_clips.values():
            if set(item["views"]) != conditions or set(item["guarded_baseline"]) != conditions:
                raise ValueError(f"Joint checkpoint conditions differ: {clip_key(item)}")
            for condition in NATIVE_MASKS:
                if condition not in conditions:
                    continue
                baseline = item["guarded_baseline"][condition]
                if any(baseline[field] != item[field] for field in FIELDS) or baseline["condition"] != condition:
                    raise ValueError(f"Joint checkpoint baseline identity differs: {clip_key(item)} / {condition}")
                yield {**baseline, "run_id": run_id}

    write_atomic(path, records(), lines=True)


def capture_clip(media, clip, light, old, head, fusion, args, scratch, conditions):
    from scripts.desktop_light_mer_runtime import infer_media

    views, arrays, preparation, baseline = {}, {}, {}, {}
    started = perf_counter()
    native_cache, legacy_cache = {}, {}
    for condition, expected in NATIVE_MASKS.items():
        if condition not in conditions:
            continue
        row = clip[condition]
        options = frozen_baseline.common_options(row, scratch / "reference.txt")
        primary = infer_media(media, assets=args.assets, device=args.device, session=light, prepared_cache=native_cache,
                              head_features=True, head_profile=head, **options)
        frozen_baseline.checked_result(row, primary, features=True)
        observed = primary["used_modalities"]
        original = frozen_baseline.normalize(primary)
        classified = primary.get("head_prediction")
        if primary["status"] == "ok" and (not classified or classified["status"] != "ok"):
            raise RuntimeError(f"Frozen classification head unavailable for {clip_key(row)} / {condition}")
        old_head = frozen_baseline.normalize(classified, observed) if classified and classified["status"] == "ok" else original
        text = primary.get("transcript") or ""
        reference = frozen_baseline.normalized_reference(row)
        if (condition == "no_text" and text) or (condition == "no_audio" and text != reference):
            raise ValueError(f"Raw text violates the fixed-transcript protocol: {clip_key(row)} / {condition}")
        evidence = old.predict_media(media, condition, transcript=None if condition == "no_text" else text,
                                     cache=legacy_cache if not args.independent_legacy else None)
        frozen_baseline.verify_prediction(row, evidence, "legacy teacher")
        guarded = frozen_baseline.guarded_result(row, original, old_head, frozen_baseline.normalize(evidence), fusion)
        guarded.update(baseline_source="raw_recomputed_joint", reference_sha256=text_hash(reference),
                       transcript_sha256=text_hash(text))
        baseline[condition] = guarded
        arrays.update(packed_features(condition, primary.get("head_features", {}), expected, observed))
        timing, transcription = primary["timing"], primary.get("transcription", {})
        views[condition] = view_record(expected, observed, primary, text, transcription.get("source", "none"),
                                       transcription.get("status", "skipped"), timing["total_s"], timing["stages_s"])
        preparation[condition] = primary.get("media_preparation", {})

    timing = {"total_s": perf_counter() - started, "timing_protocol": "same-clip preparation reuse; view times are marginal"}
    return views, arrays, timing, preparation, baseline


def verify_independent(media, clip, light, old, head, fusion, scratch, baseline):
    from math import isclose

    for condition, actual in baseline.items():
        expected = frozen_baseline.measure(clip[condition], media, scratch / "parity-reference.txt", light, old, head, fusion)
        key = (*clip_key(clip[condition]), condition)
        if actual["transcript_sha256"] != expected["transcript_sha256"]:
            raise ValueError(f"Shared and independent transcript differ: {key}")
        for arm in ("light", "head", "legacy", "unguarded", "guarded"):
            left, right = actual[arm], expected[arm]
            if (left["label"] != right["label"] or left["status"] != right["status"]
                    or set(left["used_modalities"]) != set(right["used_modalities"])):
                raise ValueError(f"Shared and independent evidence or label differ: {key} / {arm}")
            if left["scores"] is None and right["scores"] is None:
                continue
            if (left["scores"] is None or right["scores"] is None or left["scores"].keys() != right["scores"].keys()
                    or any(not isclose(value, right["scores"][label], abs_tol=1e-6, rel_tol=1e-6)
                           for label, value in left["scores"].items())):
                raise ValueError(f"Shared and independent scores differ: {key} / {arm}")
    return len(baseline)


def run(args):
    clips = load_roster(args.roster)
    expected_splits = {("cmma", "valid")} if args.allow_development else {("cmma", "test"), ("chsims", "test")}
    if any(key[:2] not in expected_splits for key in clips):
        raise ValueError("The roster must contain official-test originals or explicitly opt into CMMA development originals")
    conditions = {args.condition} if args.condition else set(NATIVE_MASKS)
    head, fusion, _, old_files = frozen_baseline.original_heads()
    args.mode, args.share_native_preparation, args.verify_native = "native", True, 0
    definition = protocol(args, args.roster.resolve())["protocol"]
    definition.update(masks={name: modalities for name, modalities in definition["masks"].items() if name in conditions},
                      artifact_schema="native-and-guarded-one-per-clip-v1", independent_legacy=args.independent_legacy,
                      verify_independent=args.verify_independent, baseline_files=old_files)
    definition["files"][str(Path(__file__).resolve())] = hash_file(Path(__file__))
    identity = {"id": json_hash(definition), "protocol": definition}
    index, receipt = args.output / "index.jsonl", args.output / "identity.json"
    baseline = args.output / "guarded-baseline.jsonl"

    if args.preflight:
        if index.exists() and (not receipt.exists() or json.loads(receipt.read_bytes()) != identity):
            raise ValueError("Existing checkpoint does not match the current joint protocol")
        done, torn = load_capture(index, args.output, clips, identity)
        pending = [clip for key, clip in clips.items() if key not in done][:args.limit]
        for clip in pending:
            checked_media(clip)
        print(json.dumps({"run_id": identity["id"], "clips": len(clips), "completed": len(done), "verified": len(pending),
                          "by_dataset": Counter(key[0] for key in clips), "conditions": sorted(conditions),
                          "incomplete_index_line": torn}, ensure_ascii=False), flush=True)
        return

    with cache_lock(index):
        if receipt.exists():
            if json.loads(receipt.read_bytes()) != identity:
                raise ValueError("Cannot resume after the joint raw capture protocol changed")
        elif index.exists() or baseline.exists():
            raise ValueError("The joint checkpoint is missing its identity receipt")
        else:
            atomic_json(receipt, identity)
        done, torn = load_capture(index, args.output, clips, identity, repair=True)
        if torn:
            print("Discarded a partial final index line and will regenerate the clip.", flush=True)
        pending = [clip for key, clip in clips.items() if key not in done][:args.limit]
        print(f"Joint raw capture {len(done)}/{len(clips)}; {len(pending)} original clips scheduled", flush=True)
        if baseline.exists() or not pending:
            baseline_views(baseline, done, conditions, identity["id"])
        if not pending:
            return

        configure_worker()
        from scripts.desktop_light_mer_runtime import WorkerSession
        from scripts.light_mer_legacy_teacher import LegacyTeacher

        light = WorkerSession("parallel")
        old = LegacyTeacher(RUNTIME / "chsims-teacher", models=PROJECT / "models", use_semantic_embeddings=False)
        elapsed = []
        with TemporaryDirectory(prefix="joint-raw-", dir=args.output) as temporary:
            scratch = Path(temporary)
            for number, clip in enumerate(pending, 1):
                start = perf_counter()
                media, census = checked_media(clip), clip["complete"]
                views, arrays, timing, preparation, old_rows = capture_clip(media, clip, light, old, head, fusion,
                                                                             args, scratch, conditions)
                if len(done) < args.verify_independent:
                    timing["independent_masks_verified"] = verify_independent(media, clip, light, old, head, fusion, scratch,
                                                                              old_rows)
                feature_file = vault_name(census)
                destination = args.output / feature_file
                store_features(destination, arrays)
                record = {**{field: census[field] for field in FIELDS}, "mode": "native", "run_id": identity["id"],
                          "feature_file": feature_file, "feature_sha256": hash_file(destination), "views": views,
                          "guarded_baseline": old_rows, "capture_timing": timing, "media_preparation": preparation}
                append_index(index, record)
                done[clip_key(census)] = record
                elapsed.append(perf_counter() - start)
                if number == 1 or number % 8 == 0 or number == len(pending):
                    recent = mean(elapsed[-16:])
                    print(f"Joint raw capture {len(done)}/{len(clips)}; {recent:.2f} s/clip recently; "
                          f"scheduled ETA {(len(pending) - number) * recent:.0f} s", flush=True)
        baseline_views(baseline, done, conditions, identity["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Maximum additional originals in this invocation")
    parser.add_argument("--condition", choices=("no_audio",), help="Use only the no-audio condition for the full four-mask roster")
    parser.add_argument("--allow-development", action="store_true", help="Accept only official CMMA validation originals")
    parser.add_argument("--independent-legacy", action="store_true", help="Disable reuse of legacy evidence across conditions")
    parser.add_argument("--verify-independent", type=int, default=2, help="Verify all requested masks against independent calls for the first N clips")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.verify_independent < 0:
        parser.error("Use a positive clip limit and non-negative parity count")
    args.output = args.output.resolve()
    run(args)


if __name__ == "__main__":
    main()
