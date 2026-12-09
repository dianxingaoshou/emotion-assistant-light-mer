"""Probe frozen Light-MER audio and visual evidence after withholding the transcript."""

from __future__ import annotations

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from scripts.capture_light_mer_modal_contribution import (
    DEFAULT_ASSETS, FIELDS, LABELS, MODAL_TOKEN, append_index, atomic_json,
    cache_lock, clip_key, configure_worker, hash_file, json_hash,
    masked_projection, original_reference, protocol, text_hash,
)
from scripts.evaluate_modal_contribution import rows


SCHEMA = "light-mer-no-text-branched-evidence-v1"
VIEWS = {"av": ("audio", "visual"), "audio": ("audio",), "visual": ("visual",)}
NO_TEXT_HASH = text_hash("")


def input_rows(roster, baseline):
    clips = {}
    media_hashes = set()
    for row in rows(roster):
        if row["condition"] != "no_text":
            continue
        key = clip_key(row)
        if (key in clips or row["sha256"] in media_hashes or row["dataset"] not in {"chsims", "cmma", "mer2023"}
                or row["truth"] not in LABELS or original_reference(row) or not row["source"] or not row["media"]):
            raise ValueError(f"Invalid or duplicate no-text original: {key}")
        clips[key] = row
        media_hashes.add(row["sha256"])
    archived = {}
    for row in rows(baseline):
        key = clip_key(row)
        if row["condition"] != "no_text" or key not in clips:
            continue
        if key in archived or any(row[field] != clips[key][field] for field in FIELDS):
            raise ValueError(f"No-text baseline does not match the original: {key}")
        for name in ("transcript_sha256", "reference_sha256"):
            if name in row and row[name] != NO_TEXT_HASH:
                raise ValueError(f"No-text baseline unexpectedly contains text: {key}")
        archived[key] = row["light"]
    if not clips or archived.keys() != clips.keys():
        raise ValueError("No-text baseline does not cover all originals in the manifest")
    return clips, archived


def checked_original(row):
    media = Path(row["media"]).resolve()
    if hash_file(media) != row["sha256"]:
        raise ValueError(f"Original media SHA-256 changed: {clip_key(row)}")
    return media


def parity(actual, archived):
    scores, original = actual["scores"], archived["scores"]
    if scores is None or original is None:
        delta = 0.0 if scores is original else None
    else:
        delta = max(abs(scores[label] - original[label]) for label in LABELS) if set(scores) == set(original) == set(LABELS) else None
    return {
        "status_equal": actual["status"] == archived["status"],
        "label_equal": actual["label"] == archived["label"],
        "modalities_equal": set(actual["used_modalities"]) == set(archived["used_modalities"]),
        "max_score_delta": delta,
        "equal": (actual["status"] == archived["status"] and actual["label"] == archived["label"]
                  and set(actual["used_modalities"]) == set(archived["used_modalities"])
                  and delta is not None and isclose(delta, 0.0, abs_tol=1e-6)),
    }


def predict_views(media, session, args):
    import torch
    from scripts.desktop_light_mer_runtime import _metadata
    from scripts.light_mer_adapter import SAMPLE_RATE, _audio_windows, decode_audio, timed

    started, stages = perf_counter(), {}
    model = session.light_mer(args.assets, args.device, stages)
    with timed(stages, "metadata"):
        kind, duration, has_audio = _metadata(media)
        if duration is not None and (not isfinite(duration) or not 0 < duration <= 60):
            raise ValueError(f"Unsupported no-text clip duration: {media}")
    preparation = {"decoded_frames": 0, "face_frames": 0, "masked_text_boxes": 0}
    pixels = None
    if kind == "video":
        pixels, preparation = model._prepare_visual(media, "", stages)
    with timed(stages, "audio_decode"):
        pcm = decode_audio(media) if has_audio else None
    with timed(stages, "input_preprocessing"):
        images = None if pixels is None else model.visual_processor(
            images=pixels, return_tensors="pt").pixel_values.to(model.device)
        audio = None if pcm is None else model.audio_processor(
            [_audio_windows(pcm)], sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values[0].to(model.device)
    with timed(stages, "project_evidence"), torch.inference_mode():
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            encoded = model.model.project_evidence(images, audio)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
    predictions, by_available = {}, {}
    for name, expected in VIEWS.items():
        selected = masked_projection(encoded, expected)
        observed = tuple(key for key in expected if MODAL_TOKEN[key] in selected["tokens"])
        if observed not in by_available:
            tokens_expected = {MODAL_TOKEN[key] for key in observed}
            if len(observed) == 2:
                tokens_expected.add("<MultiHere>")
            with torch.inference_mode():
                with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
                    tokens = model.model.fuse_evidence(selected)
                if set(tokens) != tokens_expected:
                    raise ValueError(f"Unexpected modality token set for {name}: {media}")
                label, scores, mass = model._classify(tokens, "") if tokens else (None, None, None)
                if model.device.type == "cuda" and tokens:
                    torch.cuda.synchronize(model.device)
            by_available[observed] = {
                "status": "ok" if observed else "insufficient_evidence", "label": label, "scores": scores,
                "used_modalities": list(observed), "raw_label_probability": mass,
            }
        predictions[name] = by_available[observed]
    return {
        **predictions, "audio_available": pcm is not None, "visual_available": pixels is not None,
        "duration_s": duration, "audio_samples": len(pcm) if pcm is not None else 0,
        "media_preparation": preparation,
        "capture_timing": {"total_s": perf_counter() - started, "shared_stages_s": stages},
    }


def checkpoint(path, clips, run_id, *, repair=False):
    result, offset = {}, 0
    if not path.exists():
        return result, False
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            if repair:
                with path.open("r+b") as stream:
                    stream.truncate(offset)
            return result, True
        offset += len(line)
        row = json.loads(line)
        key = clip_key(row)
        if (key in result or key not in clips or row["run_id"] != run_id
                or row["condition"] != "no_text" or row["transcript_sha256"] != NO_TEXT_HASH
                or any(row[field] != clips[key][field] for field in FIELDS)
                or not row["archived_av_parity"]["equal"]):
            raise ValueError(f"Changed identity or invalid evidence in saved no-text probe: {key}")
        for name, allowed in VIEWS.items():
            if not set(row[name]["used_modalities"]).issubset(allowed):
                raise ValueError(f"Unexpected saved modalities for {key} / {name}")
        result[key] = row
    return result, False


def run(args):
    clips, archived = input_rows(args.roster, args.baseline)
    args.mode, args.share_native_preparation, args.verify_native = "controlled", False, 0
    definition = protocol(args, args.roster.resolve())["protocol"]
    definition.pop("features")
    definition.pop("feature_width")
    definition.update(artifact_schema=SCHEMA, masks=VIEWS, text="zero transcript and no ASR in all three views",
                      subtitle_mode="parallel", archived_baseline=str(args.baseline.resolve()), score_tolerance=1e-6)
    definition = json.loads(json.dumps(definition))
    definition["files"].update({str(path.resolve()): hash_file(path) for path in (Path(__file__), args.baseline)})
    receipt = {"id": json_hash(definition), "protocol": definition}
    output, identity = (args.output / name for name in ("predictions.jsonl", "identity.json"))

    def check_receipt():
        if identity.exists() and json.loads(identity.read_bytes()) != receipt:
            raise ValueError("Existing no-text probe checkpoint has a different protocol")
        if output.exists() and not identity.exists():
            raise ValueError("No-text probe checkpoint is missing its protocol receipt")

    if args.preflight:
        check_receipt()
        completed, torn = checkpoint(output, clips, receipt["id"])
        pending = [row for key, row in clips.items() if key not in completed][:args.limit]
        for row in pending:
            checked_original(row)
        print(json.dumps({"id": receipt["id"], "originals": len(clips), "completed": len(completed),
                          "verified": len(pending), "incomplete_index_line": torn}), flush=True)
        return

    with cache_lock(output):
        check_receipt()
        if not identity.exists():
            atomic_json(identity, receipt)
        completed, torn = checkpoint(output, clips, receipt["id"], repair=True)
        if torn:
            print("Discarded the incomplete final line and will regenerate that original.", flush=True)
        pending = [row for key, row in clips.items() if key not in completed][:args.limit]
        print(f"No-text Light-MER evidence {len(completed)}/{len(clips)}; {len(pending)} originals scheduled", flush=True)
        if not pending:
            return
        configure_worker()
        from scripts.desktop_light_mer_runtime import WorkerSession

        session, elapsed = WorkerSession("parallel"), []
        count = len(completed)
        for number, row in enumerate(pending, 1):
            started = perf_counter()
            prediction = predict_views(checked_original(row), session, args)
            agreement = parity(prediction["av"], archived[clip_key(row)])
            if not agreement["equal"]:
                raise ValueError(f"Fresh no-text AV result differs from archived raw Light-MER for {clip_key(row)}: {agreement}")
            append_index(output, {**{field: row[field] for field in FIELDS}, "condition": "no_text",
                                  "run_id": receipt["id"], "transcript_sha256": NO_TEXT_HASH,
                                  "archived_av_parity": agreement, **prediction})
            elapsed.append(perf_counter() - started)
            if number == 1 or number % 12 == 0 or number == len(pending):
                recent = mean(elapsed[-16:])
                print(f"No-text Light-MER evidence {count + number}/{len(clips)}; {recent:.2f} s/clip recently; "
                      f"scheduled ETA {(len(pending) - number) * recent:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Maximum additional originals in this invocation")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.output, args.assets = args.output.resolve(), args.assets.resolve()
    run(args)


if __name__ == "__main__":
    main()
