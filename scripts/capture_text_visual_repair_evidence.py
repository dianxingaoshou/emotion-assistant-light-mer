"""Capture independent Chinese lexical and temporal face evidence from audio-masked originals."""

import argparse
from collections import Counter
import json
from math import log1p
from pathlib import Path
import re
from time import perf_counter
import unicodedata

from scripts.capture_light_mer_modal_contribution import (
    FIELDS, LABELS, PROJECT, append_index, atomic_json, cache_lock,
    clip_key, hash_file, original_reference, text_hash,
)

import numpy as np

from emotion_assistant import chinese_emotions, chinese_dimensions
from emotion_assistant.chinese_affect import HAN
from emotion_assistant.file_tracks import Track, open_media, video_frames
from emotion_assistant.models import ModelHub, VISUAL_LABELS


TEXT_CUES = ("han", "clauses", "questions", "exclamations", "quotes", "negation", "contrast", "ellipsis")
TEXT_FEATURES = (*chinese_emotions.LABEL_NAMES, "has_cped", *("log1p_" + cue for cue in TEXT_CUES))
VISUAL_FEATURES = tuple(f"{statistic}_{emotion}" for statistic in ("mean", "std", "late_minus_early", "max")
                        for emotion in VISUAL_LABELS)
CLAUSE = re.compile(r"[,，.。!?！？;；:：、\s]+")
QUESTION = re.compile("[?？]")
EXCLAMATION = re.compile("[!！]")
QUOTE = re.compile("[“”「」『』\"']")
NEGATION = re.compile("没有|不是|并非|不必|不要|不会|不能|不想|别|没|不|无|未")
CONTRAST = re.compile("但是|可是|不过|然而|反而|而是|却|倒是|只是|虽然|尽管")
ELLIPSIS = re.compile(r"…+|\.{3,}")
FRAMES = 8
MAX_FRAME_SIDE = 960
MIN_TRACK_IOU = 0.15
VERSION = "text-visual-independent-evidence-v1"


def collect_rosters(paths, dataset=None):
    selected, seen_hashes = {}, {}
    for path in paths:
        with path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["condition"] != "no_audio" or (dataset is not None and dataset != row["dataset"]):
                    continue
                key = clip_key(row)
                media_hash = row["sha256"]
                if (row["dataset"] not in {"chsims", "cmma"} or row["truth"] not in LABELS
                        or not row["source"] or not row["media"] or len(media_hash) != 64):
                    raise ValueError(f"Invalid original no_audio identity: {key}")
                if seen_hashes.setdefault(media_hash, key) != key:
                    raise ValueError(f"One raw original is assigned to different clip keys: {key}")
                saved = selected.setdefault(key, row)
                if (any(saved[field] != row[field] for field in (*FIELDS, "media"))
                        or original_reference(saved) != original_reference(row)):
                    raise ValueError(f"Conflicting references for original clip {key}")
    if not selected:
        raise ValueError("No no_audio originals found")
    return selected


def lexical_profile(text, cped):
    if not text:
        return None, "no_text", None
    lexical = unicodedata.normalize("NFKC", text)
    status, distribution = (chinese_emotions.score_text(text, cped) if cped is not None
                            else ("model_unavailable", None))
    cues = (len(HAN.findall(lexical)), sum(bool(piece) for piece in CLAUSE.split(lexical)),
            *(len(pattern.findall(lexical)) for pattern in (QUESTION, EXCLAMATION, QUOTE, NEGATION, CONTRAST, ELLIPSIS)))
    scores = distribution.tolist() if distribution is not None else [0.0] * len(chinese_emotions.LABEL_NAMES)
    dimensions = chinese_dimensions.predict_chinese_dimensions(text)
    axes = {axis: value["score"] for axis, value in dimensions["dimensions"].items()} or None
    return [*scores, int(distribution is not None), *(log1p(value) for value in cues)], status, axes


def video_track(path):
    with open_media(path) as media:
        if not media.streams.video:
            return None
        stream = media.streams.video[0]
        start = float(stream.start_time * stream.time_base) if stream.start_time is not None else None
        duration = float(stream.duration * stream.time_base) if stream.duration else None
        return Track(stream.index, start, duration)


def box_iou(first, second):
    x1, y1, w1, h1 = first
    x2, y2, w2, h2 = second
    overlap_x = max(0., min(x1 + w1, x2 + w2) - max(x1, x2))
    overlap_y = max(0., min(y1 + h1, y2 + h2) - max(y1, y2))
    intersection = overlap_x * overlap_y
    union = w1 * h1 + w2 * h2 - intersection
    return intersection / union if union else 0.


def frame_profile(image, position, stamp, hub, key):
    import cv2

    height, width = image.shape[:2]
    if max(height, width) > MAX_FRAME_SIDE:
        ratio = MAX_FRAME_SIDE / max(height, width)
        image = cv2.resize(image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
        height, width = image.shape[:2]
    observation = hub.analyze_frame(image, key, stamp, stamp + .001)
    metrics = observation["quality_metrics"]
    raw = observation.get("raw_scores") or {}
    scores = [float(raw[emotion]) for emotion in VISUAL_LABELS] if set(raw) == set(VISUAL_LABELS) else None
    if scores is not None and (not np.isfinite(scores).all() or min(scores) < 0. or not np.isclose(sum(scores), 1.)):
        scores = None
    raw_box = observation.get("face_box")
    box = ([raw_box[0] / width, raw_box[1] / height, raw_box[2] / width, raw_box[3] / height]
           if raw_box is not None else None)
    return {"position": position, "time_s": stamp, "reason": observation["reason"], "decision_eligible": observation["valid"],
            "quality": float(observation["quality"]), "face_count": metrics.get("face_count", 0),
            "face_box": box, "face_metrics": metrics, "raw_scores": scores}


def temporal_summary(frames):
    single = [frame for frame in frames if frame["face_count"] == 1 and frame["face_box"] is not None]
    overlap = [box_iou(left["face_box"], right["face_box"]) for left, right in zip(single, single[1:])]
    supported = [frame for frame in single if frame["raw_scores"] is not None and frame["quality"] > 0.0]
    report = {"sampled_frames": len(frames), "usable_frames": len(supported), "single_faces": len(single),
              "continuity_min_iou": min(overlap, default=None), "frame_reasons": dict(Counter(frame["reason"] for frame in frames)),
              "frames": frames}
    if any(frame["face_count"] > 1 for frame in frames):
        return None, 0., {"status": "multiple_faces", **report}
    if any(value < MIN_TRACK_IOU for value in overlap):
        return None, 0., {"status": "discontinuous_face_boxes", **report}
    if len(supported) < 3:
        return None, 0., {"status": "insufficient_quality_frames", **report}

    values = np.array([frame["raw_scores"] for frame in supported], dtype=float)
    weights = np.array([frame["quality"] for frame in supported], dtype=float)
    mean = np.average(values, axis=0, weights=weights)
    std = np.sqrt(np.average((values - mean) ** 2, axis=0, weights=weights))
    boundary = len(supported) // 2
    early = np.average(values[:boundary], axis=0, weights=weights[:boundary])
    late = np.average(values[boundary:], axis=0, weights=weights[boundary:])
    quality = float(weights.sum() / len(frames))
    features = np.concatenate((mean, std, late - early, values.max(axis=0))).tolist()
    return features, quality, {"status": "available", **report}


def observe_frames(path, hub, key):
    import av

    track = video_track(path)
    if track is None:
        return None, 0., {"status": "no_video"}
    base = min(0., track.start) if track.start is not None else 0.
    try:
        frames = [frame_profile(image, position, stamp, hub, key) for image, position, stamp, _ in
                  video_frames(path, track, base, lambda: None, {}, FRAMES, .035)]
    except (av.FFmpegError, ValueError) as exc:
        return None, 0., {"status": "decode_error", "detail": str(exc)[:160]}
    return temporal_summary(frames)


def checkpoint(path, selected):
    if not path.is_file():
        return {}
    done = {}
    with path.open("r+b") as handle:
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                handle.seek(start)
                handle.truncate()
                break
            row = json.loads(line)
            key = clip_key(row)
            if (key in done or key not in selected or any(row[field] != selected[key][field] for field in FIELDS)
                    or row["transcript_sha256"] != text_hash(original_reference(selected[key]))):
                raise ValueError(f"Checkpoint media or transcript differs: {key}")
            done[key] = row
    return done


def capture(args):
    import cv2

    cv2.setNumThreads(1)
    selected = collect_rosters(args.roster, args.dataset)
    output = args.output.resolve()
    if output in {path.resolve() for path in args.roster}:
        raise ValueError("Evidence output would replace a roster")
    model_dir = PROJECT / "models"
    receipt = output.with_suffix(".identity.json")
    identity = {"version": VERSION, "dataset": args.dataset,
                "rosters": {str(path.resolve()): hash_file(path) for path in args.roster},
                "files": {str(path.resolve()): hash_file(path) for path in
                          (Path(__file__), model_dir / "manifest.json", chinese_emotions.ASSET, chinese_dimensions.ASSET)},
                "text_features": TEXT_FEATURES, "visual_features": VISUAL_FEATURES}
    identity = json.loads(json.dumps(identity))
    with cache_lock(output):
        if receipt.exists():
            if json.loads(receipt.read_bytes()) != identity:
                raise ValueError("Cannot resume evidence after changing code, weights, or rosters")
        elif output.exists():
            raise ValueError("Evidence checkpoint lacks a protocol receipt")
        else:
            atomic_json(receipt, identity)
        done = checkpoint(output, selected)
        pending = [row for key, row in selected.items() if key not in done][:args.limit]
        print(f"{len(done)}/{len(selected)} originals captured, {len(pending)} to run", flush=True)
        if not pending:
            return
        hub = ModelHub(model_dir, enable_asr=False)
        flags = hub.load_visual()
        if not all(item["ready"] for item in flags.values()):
            raise RuntimeError(f"Pinned visual models failed to load: {flags}")
        cped = chinese_emotions._bundled_model()
        start = perf_counter()
        for number, row in enumerate(pending, 1):
            media = Path(row["media"]).resolve(strict=True)
            if hash_file(media) != row["sha256"]:
                raise ValueError(f"Raw media checksum mismatch: {clip_key(row)}")
            transcript = original_reference(row)
            text, text_status, axes = lexical_profile(transcript, cped)
            visual, visual_quality, diagnostics = observe_frames(media, hub, row["id"])
            record = {**{field: row[field] for field in FIELDS}, "transcript_sha256": text_hash(transcript),
                      "text": text, "text_status": text_status, "text_dimensions": axes,
                      "visual": visual, "visual_quality": visual_quality, "visual_diagnostics": diagnostics}
            append_index(output, record)
            done[clip_key(row)] = record
            if number % 32 == 0 or number in (1, len(pending)):
                print(f"{len(done)}/{len(selected)} original clips; {number/(perf_counter() - start):.2f} clips/s; "
                      f"{sum(item['visual'] is not None for item in done.values())} usable visual tracks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, action="append", required=True)
    parser.add_argument("--dataset", choices=("chsims", "cmma"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Clip limit must be positive")
    capture(args)


if __name__ == "__main__":
    main()
