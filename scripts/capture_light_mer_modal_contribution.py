"""Capture controlled modality subsets and native masks from frozen Light-MER."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter


RELEASE = Path(__file__).resolve().parents[1]
PROJECT = RELEASE.parents[2]
os.environ.setdefault("EMOTION_ASSISTANT_STATE_ROOT", str(PROJECT))

from scripts.benchmark_wemm_light_mer import atomic_json, cache_lock, hash_file, json_hash
from scripts.desktop_light_mer_runtime import DEFAULT_ASSETS, STAGE_SHA256


MODALITIES = ("audio", "text", "visual")
LABELS = ("negative", "neutral", "positive")
NATIVE_MASKS = {
    "complete": MODALITIES,
    "no_visual": ("audio", "text"),
    "no_audio": ("text", "visual"),
    "no_text": ("audio", "visual"),
}
CONTROLLED_MASKS = {**NATIVE_MASKS, "text_only": ("text",), "audio_only": ("audio",), "visual_only": ("visual",)}
MODAL_TOKEN = {"audio": "<AudioHere>", "visual": "<FaceHere>"}
FIELDS = ("dataset", "split", "id", "source", "truth", "sha256")
WIDTH = 1024


def clip_key(row):
    return tuple(row[field] for field in ("dataset", "split", "id"))


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def original_reference(row):
    return row["transcript"].removeprefix("\ufeff").strip()


def load_roster(path):
    clips = defaultdict(dict)
    media_keys = {}
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            key, condition = clip_key(row), row["condition"]
            if condition not in NATIVE_MASKS or condition in clips[key]:
                raise ValueError(f"Unknown or repeated original mask: {key} {condition}")
            if (row["dataset"] not in {"chsims", "cmma"} or row["truth"] not in LABELS
                    or not row["source"] or not row["media"] or len(row["sha256"]) != 64):
                raise ValueError(f"Invalid input identity: {key}")
            if bool(original_reference(row)) != (condition == "no_audio"):
                raise ValueError(f"Reference must be present only on the original no_audio row: {key}")
            if media_keys.setdefault(row["sha256"], key) != key:
                raise ValueError(f"Original media repeated under different identifiers: {key}")
            clips[key][condition] = row
    if not clips:
        raise ValueError(f"No original media in {path}")
    for key, clip in clips.items():
        if set(clip) != set(NATIVE_MASKS):
            raise ValueError(f"Original roster does not have four masks for {key}")
        first = clip["complete"]
        if any(any(row[field] != first[field] for field in (*FIELDS, "media")) for row in clip.values()):
            raise ValueError(f"Contradictory clip identities across masks: {key}")
    return clips


def checked_media(clip):
    row = clip["complete"]
    media = Path(row["media"]).resolve()
    if hash_file(media) != row["sha256"]:
        raise ValueError(f"Original media SHA-256 changed: {clip_key(row)} {media}")
    return media


def protocol(args, roster):
    assets = Path(args.assets).resolve()
    asset_receipt = assets / "manifest.json"
    verify = json.loads(asset_receipt.read_text(encoding="utf-8-sig"))
    if verify["stage_sha256"] != STAGE_SHA256:
        raise ValueError("Run requires the pinned original Light-MER Stage 2 weights")
    modules = ("scripts/desktop_light_mer_runtime.py", "scripts/light_mer_adapter.py", "scripts/light_mer_subtitle.py",
               "emotion_assistant/models.py", "emotion_assistant/file_tracks.py", "emotion_assistant/paths.py")
    sources = [Path(__file__), *(RELEASE / name for name in modules), roster, asset_receipt]
    masks = CONTROLLED_MASKS if args.mode == "controlled" else NATIVE_MASKS
    definition = {
        "mode": args.mode, "device": args.device, "stage_sha256": STAGE_SHA256, "assets": str(assets),
        "roster_path": str(roster), "masks": {name: list(mask) for name, mask in masks.items()},
        "artifact_schema": "one-per-clip-index-and-float32-npz-v1", "features": [*MODALITIES, "fused"],
        "files": {str(path.resolve()): hash_file(path) for path in sources},
        "state_root": os.environ["EMOTION_ASSISTANT_STATE_ROOT"], "feature_width": WIDTH,
        "native_share_preparation": args.share_native_preparation, "native_pairs_check": args.verify_native,
        "text": "one author reference from the no_audio row for every controlled text-bearing subset; in native evaluation "
                "the author reference is no_audio only, complete/no_visual obtain local ASR, and no_text is withheld",
    }
    return {"id": json_hash(definition), "protocol": definition}


def load_capture(index_path, destination, clips, identity, *, repair=False):
    if not index_path.is_file():
        return {}, False
    data = index_path.read_bytes()
    result, offset = {}, 0
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            if repair:
                with index_path.open("r+b") as handle:
                    handle.truncate(offset)
            return result, True
        offset += len(line)
        row = json.loads(line)
        key = clip_key(row)
        if key in result or key not in clips or row["run_id"] != identity["id"]:
            raise ValueError(f"Duplicate or changed output identity: {key}")
        census = clips[key]["complete"]
        if any(row[field] != census[field] for field in FIELDS):
            raise ValueError(f"Saved feature identity changed: {key}")
        expected = vault_name(census)
        if row["feature_file"] != expected or row["feature_sha256"] != hash_file(destination / expected):
            raise ValueError(f"Saved NPZ is missing or has changed: {key}")
        result[key] = row
    return result, False


def vault_name(row):
    digest = json_hash([*clip_key(row), row["sha256"]])[:32]
    return f"features/{digest}.npz"


def append_index(path, record):
    with path.open("a", encoding="utf-8", newline="\n") as file:
        json.dump(record, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())


def store_features(path, arrays):
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        np.savez_compressed(file, **arrays)
        file.flush()
        os.fsync(file.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def packed_features(name, features, expected, available):
    import numpy as np

    if not set(available) <= set(expected):
        raise ValueError(f"Withheld evidence reached output {name}: {available}")
    blocks = {*available, "fused"} if available else set()
    if set(features) != blocks:
        raise ValueError(f"Unexpected feature blocks for {name}: {set(features)} vs {blocks}")
    packed = {}
    for block, vector in features.items():
        array = np.asarray(vector, dtype=np.float32)
        if array.shape != (WIDTH,) or not np.all(np.isfinite(array)):
            raise ValueError(f"Invalid feature shape or value for {name}/{block}")
        packed[f"{name}__{block}"] = array
    return packed


def view_record(expected, observed, result, text, transcript_source, transcript_status, wall_s, stages):
    return {"requested_modalities": list(expected), "observed_modalities": list(observed), "status": result["status"],
            "label": result["label"], "scores": result["scores"], "raw_label_probability": result.get("raw_label_probability"),
            "transcript_source": transcript_source, "transcript_status": transcript_status,
            "transcript_sha256": text_hash(text), "wall_s": wall_s, "stages_s": stages}


def configure_worker():
    from emotion_assistant.paths import RUNTIME, STATE_ROOT, configure_environment

    configure_environment()
    for path in (RUNTIME / "uemo-d1/deps", STATE_ROOT / ".venv/Lib/site-packages"):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.append(str(path))


def masked_projection(encoded, selected):
    """Remove the physical token and summary before AV interaction or Qwen."""
    return {"tokens": {token: encoded["tokens"][token] for modality, token in MODAL_TOKEN.items()
                       if modality in selected and token in encoded["tokens"]},
            "visual_summary": encoded["visual_summary"] if "visual" in selected else None,
            "audio_summary": encoded["audio_summary"] if "audio" in selected else None}


def controlled_clip(media, clip, session, args, *, parity=False):
    import torch
    from scripts.desktop_light_mer_runtime import _metadata
    from scripts.light_mer_adapter import SAMPLE_RATE, _audio_windows, decode_audio, timed

    start = perf_counter()
    stages = {}
    model = session.light_mer(Path(args.assets), args.device, stages)
    reference = original_reference(clip["no_audio"])
    with timed(stages, "metadata"):
        kind, duration, has_audio = _metadata(media)
        if kind not in ("video", "audio") or (duration is not None and (not math.isfinite(duration) or not 0 < duration <= 60)):
            raise ValueError(f"Invalid original medium for Light-MER: {media}")
    pixels, preparation = model._prepare_visual(media, "", stages) if kind == "video" else (None, {})
    with timed(stages, "audio_decode"):
        pcm = decode_audio(media) if has_audio else None
    with timed(stages, "input_preprocessing"):
        images = None if pixels is None else model.visual_processor(images=pixels, return_tensors="pt").pixel_values.to(model.device)
        audio = None if pcm is None else model.audio_processor([_audio_windows(pcm)], sampling_rate=SAMPLE_RATE,
                                                               return_tensors="pt").input_values[0].to(model.device)
    with timed(stages, "project_evidence"), torch.inference_mode():
        with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
            encoded = model.model.project_evidence(images, audio)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)

    views, arrays, previously_computed = {}, {}, {}
    for name, expected in CONTROLLED_MASKS.items():
        view_start, view_stages = perf_counter(), {}
        selected = masked_projection(encoded, expected)
        text = reference if "text" in expected else ""
        existing = tuple(modality for modality in MODALITIES if selected["tokens"].get(MODAL_TOKEN.get(modality)) is not None
                         or (modality == "text" and text))
        reuse = existing in previously_computed
        if reuse:
            result, features = previously_computed[existing]
        elif existing:
            with timed(view_stages, "model"), torch.inference_mode():
                with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=model.device.type == "cuda"):
                    tokens = model.model.fuse_evidence(selected)
                valid = {MODAL_TOKEN[key] for key in existing if key in MODAL_TOKEN}
                if {"audio", "visual"} <= set(existing):
                    valid.add("<MultiHere>")
                if set(tokens) != valid:
                    raise ValueError(f"Unexpected physical token set in {name}: {tokens.keys()}")
                captured = {}
                label, scores, mass = model._classify(tokens, text, head_capture=captured)
                if model.device.type == "cuda":
                    torch.cuda.synchronize(model.device)
            with timed(view_stages, "head_features"), torch.inference_mode():
                features = model._materialize_head_features(tokens, text, captured)
            result = {"status": "ok", "label": label, "scores": scores, "raw_label_probability": mass}
            previously_computed[existing] = result, features
        else:
            result, features = {"status": "insufficient_evidence", "label": None, "scores": None}, {}
        arrays.update(packed_features(name, features, expected, existing))
        views[name] = view_record(expected, existing, result, text, "controlled_reference" if text else "withheld",
                                  "ok" if text else "skipped", perf_counter() - view_start, view_stages)
        views[name]["reused_identical_observed_view"] = reuse

    timing = {"total_s": perf_counter() - start, "shared_stages_s": stages,
              "timing_protocol": "shared within-clip preparation and encoding; view times are marginal"}
    if parity:
        timing["native_parity_checked"] = verify_native(media, clip, session, args, views, arrays)
    return views, arrays, timing, preparation


def native_view(media, name, text, scratch, session, args, cache):
    from scripts.desktop_light_mer_runtime import infer_media

    reference = scratch / "reference.txt"
    if text:
        reference.write_text(text, encoding="utf-8")
    result = infer_media(media, assets=Path(args.assets), device=args.device, session=session, condition=name,
                         transcript_file=reference if text else None, head_features=True, prepared_cache=cache)
    if result["status"] not in {"ok", "insufficient_evidence"}:
        raise RuntimeError(f"Native {name} feature capture failed for {media}: {result['status']} {result['reasons']}")
    return result


def verify_native(media, clip, session, args, views, arrays):
    import numpy as np

    count = 0
    reference = original_reference(clip["no_audio"])
    with TemporaryDirectory(dir=args.output, prefix="native-mask-parity-") as folder:
        scratch, cache = Path(folder), {}
        for name, expected in NATIVE_MASKS.items():
            text = reference if "text" in expected else ""
            result = native_view(media, name, text, scratch, session, args, cache)
            compared = views[name]
            if (result["status"] != compared["status"] or result["label"] != compared["label"]
                    or set(result["used_modalities"]) != set(compared["observed_modalities"])):
                raise ValueError(f"Controlled and native evidence or label differs in {name}: {media}")
            if result["scores"] and any(abs(result["scores"][key] - compared["scores"][key]) > 1e-6 for key in LABELS):
                raise ValueError(f"Controlled and native scores differ in {name}: {media}")
            for key, array in packed_features(name, result.get("head_features", {}), expected, result["used_modalities"]).items():
                if not np.allclose(array, arrays[key], atol=1e-6, rtol=1e-6):
                    raise ValueError(f"Controlled and native feature blocks differ in {key}: {media}")
            count += 1
    return count


def native_clip(media, clip, session, args):
    views, arrays, preparation = {}, {}, {}
    start = perf_counter()
    with TemporaryDirectory(dir=args.output, prefix="native-mask-") as folder:
        same_clip = {} if args.share_native_preparation else None
        for name, expected in NATIVE_MASKS.items():
            text = original_reference(clip[name])
            result = native_view(media, name, text, Path(folder), session, args,
                                 same_clip if same_clip is not None else {})
            observed = result["used_modalities"]
            used_transcript = result.get("transcript") or ""
            if (name == "no_text" and used_transcript) or (name == "no_audio" and used_transcript != text):
                raise ValueError(f"Native text protocol mismatch in {name}: {media}")
            arrays.update(packed_features(name, result.get("head_features", {}), expected, observed))
            transcription = result.get("transcription", {})
            timing = result["timing"]
            views[name] = view_record(expected, observed, result, used_transcript, transcription.get("source", "none"),
                                      transcription.get("status", "skipped"), timing["total_s"], timing["stages_s"])
            preparation[name] = result.get("media_preparation", {})
    return views, arrays, {"total_s": perf_counter() - start,
                          "timing_protocol": "independent native per condition" if same_clip is None
                          else "native with same-clip decode/ASR reuse; view times may be marginal"}, preparation


def run_capture(args):
    clips = load_roster(args.roster)
    identity = protocol(args, args.roster.resolve())
    args.output = args.output.resolve()
    index = args.output / "index.jsonl"
    receipt = args.output / "identity.json"
    if args.preflight:
        if index.exists() and (not receipt.exists() or json.loads(receipt.read_text(encoding="utf-8")) != identity):
            raise ValueError("Existing feature checkpoint does not match the verified protocol")
        done, partial = load_capture(index, args.output, clips, identity)
        selected = [clip for key, clip in clips.items() if key not in done][:args.limit]
        for clip in selected:
            checked_media(clip)
        print(json.dumps({"id": identity["id"], "clip_count": len(clips), "clips_done": len(done),
                          "selected_raw_sha_verified": len(selected), "by_dataset": Counter(key[0] for key in clips),
                          "groups": len({(key[0], clip['complete']['source']) for key, clip in clips.items()}),
                          "last_partial_line": partial, "mode": args.mode}, ensure_ascii=False), flush=True)
        return

    with cache_lock(index):
        if receipt.exists():
            if json.loads(receipt.read_text(encoding="utf-8")) != identity:
                raise ValueError("Cannot resume after changing source media, weights, view protocol or feature code")
        elif index.exists():
            raise ValueError("Feature checkpoint is missing its identity receipt")
        else:
            atomic_json(receipt, identity)
        done, torn = load_capture(index, args.output, clips, identity, repair=True)
        if torn:
            print("Interrupted final index line discarded; regenerating the clip", flush=True)
        todo = [clip for key, clip in clips.items() if key not in done][:args.limit]
        print(f"{identity['id']} {args.mode}: {len(done)}/{len(clips)} original clips, {len(todo)} scheduled", flush=True)
        if not todo:
            return
        configure_worker()
        from scripts.desktop_light_mer_runtime import WorkerSession

        session = WorkerSession("parallel")
        elapsed = []
        for position, clip in enumerate(todo, start=1):
            media = checked_media(clip)
            census = clip["complete"]
            started = perf_counter()
            if args.mode == "controlled":
                views, arrays, timing, preparation = controlled_clip(media, clip, session, args,
                                                                     parity=len(done) < args.verify_native)
            else:
                views, arrays, timing, preparation = native_clip(media, clip, session, args)
            feature_file = vault_name(census)
            destination = args.output / feature_file
            store_features(destination, arrays)
            record = {**{field: census[field] for field in FIELDS}, "capture_timing": timing, "media_preparation": preparation,
                      "mode": args.mode, "run_id": identity["id"], "feature_file": feature_file,
                      "feature_sha256": hash_file(destination), "views": views}
            append_index(index, record)
            done[clip_key(census)] = record
            elapsed.append(perf_counter() - started)
            if position == 1 or position % 8 == 0 or position == len(todo):
                recent = elapsed[-16:] if len(elapsed) > 1 else elapsed
                eta = (len(todo) - position) * mean(recent[1:] or recent) if len(elapsed) == 1 else (len(todo) - position) * mean(recent[-15:])
                print(f"{args.mode}: {len(done)}/{len(clips)} unique media, {len(views)} views/clip; "
                      f"recent {mean(recent):.2f} s/clip; scheduled ETA {eta:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("controlled", "native"), required=True)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="Maximum additional original clips for this invocation")
    parser.add_argument("--verify-native", type=int, default=0, help="Check the first N controlled clips with native four-mask forward calls")
    parser.add_argument("--share-native-preparation", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if ((args.limit is not None and args.limit < 1) or args.verify_native < 0
            or (args.mode == "native" and args.verify_native) or (args.mode == "controlled" and args.share_native_preparation)):
        parser.error("Invalid clip limit or mode-specific preparation/parity option")
    run_capture(args)


if __name__ == "__main__":
    main()
