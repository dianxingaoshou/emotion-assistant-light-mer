"""Capture aligned acoustic emotion and facial expression windows without text."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts.capture_light_mer_modal_contribution import (
    FIELDS, LABELS, PROJECT, append_index, atomic_json, cache_lock,
    clip_key, hash_file, json_hash, original_reference, text_hash,
)
from scripts.evaluate_modal_contribution import rows

from emotion_assistant.capture import SileroVAD
from emotion_assistant.evidence import raw_prediction_diagnostics
from emotion_assistant.file_tracks import RATE, media_info, pcm_parts, video_frames
from emotion_assistant.models import ModelHub, VERSIONS, _canonical
from emotion_assistant.temporal_neutral_guard import is_eligible


VERSION = "no-text-temporal-guard-windows-v1"
NO_TEXT = text_hash("")
WINDOW_COUNT = 3
MAX_SECONDS = 60
MAX_FRAMES = 13
MAX_FRAME_SIDE = 960
MIN_TRACK_IOU = .15
MIN_AUDIO_SECONDS = .50
MIN_VOICED_SECONDS = .192
MIN_VOICED_FRACTION = .25
MIN_AUDIO_COVERAGE = .8
MIN_KNOWN_MASS = .50
VAD_BLOCK = 512
VAD_PATH = "vad/silero_vad.onnx"


def inputs(roster, baseline):
    sources, seen_hashes = {}, set()
    for row in rows(roster):
        if row["condition"] != "no_text":
            continue
        key = clip_key(row)
        if (key in sources or row["sha256"] in seen_hashes or original_reference(row)
                or row["dataset"] not in ("chsims", "cmma", "mer2023") or row["truth"] not in LABELS
                or not row["source"] or not row["media"] or len(row["sha256"]) != 64):
            raise ValueError(f"Invalid no-text original: {key}")
        sources[key] = row
        seen_hashes.add(row["sha256"])
    matched, selected = set(), {}
    for row in rows(baseline):
        if row["condition"] != "no_text":
            continue
        key = clip_key(row)
        if key not in sources:
            continue
        if key in matched or any(sources[key][name] != row[name] for name in FIELDS):
            raise ValueError(f"Original and no-text archived baseline differ: {key}")
        if any(row.get(name, NO_TEXT) != NO_TEXT for name in ("reference_sha256", "transcript_sha256")):
            raise ValueError(f"Archived baseline had text: {key}")
        if any(set(row[name].get("used_modalities", ())) - {"audio", "visual"}
               for name in ("unguarded", "guarded")):
            raise ValueError(f"Archived baseline used a withheld modality: {key}")
        matched.add(key)
        if is_eligible(row["unguarded"], row["guarded"]):
            selected[key] = sources[key]
    if not sources or matched != sources.keys():
        raise ValueError("The no-text baseline must cover every roster original")
    return len(sources), selected


def checked_media(row):
    path = Path(row["media"]).resolve(strict=True)
    if hash_file(path) != row["sha256"]:
        raise ValueError(f"Original media hash changed: {clip_key(row)}")
    return path


def checkpoint(path, selected, run_id, *, repair=False):
    done, offset = {}, 0
    if not path.exists():
        return done, False
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            if repair:
                with path.open("r+b") as handle:
                    handle.truncate(offset)
            return done, True
        offset += len(line)
        row = json.loads(line)
        key = clip_key(row)
        if (key in done or key not in selected or row["run_id"] != run_id
                or row["condition"] != "no_text" or row["transcript_sha256"] != NO_TEXT
                or any(row[field] != selected[key][field] for field in FIELDS)):
            raise ValueError(f"Checkpoint original or no-text protocol changed: {key}")
        done[key] = row
    return done, False


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    bottom = min(first[1] + first[3], second[1] + second[3])
    intersection = max(0., right - left) * max(0., bottom - top)
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return intersection / union if union else 0.


def three_way(raw):
    scores = _canonical(raw)
    known = fsum(scores[label] for label in LABELS)
    if (not raw_prediction_diagnostics(raw)["decision_eligible"]
            or not isfinite(known) or known < MIN_KNOWN_MASS):
        return None, scores["uncertain"]
    return {label: scores[label] / known for label in LABELS}, scores["uncertain"]


def read_audio(path, track, origin, vad):
    if track is None:
        return np.empty(0, np.float32), np.empty(0, dtype=bool), np.empty(0, dtype=bool)
    pcm = np.zeros(MAX_SECONDS * RATE, np.float32)
    coverage = np.zeros(len(pcm), dtype=bool)
    end = 0
    for stamp, part in pcm_parts(path, track, origin, lambda: None):
        first = round(stamp * RATE)
        low, high = max(0, first), min(len(pcm), first + len(part))
        if high <= low:
            continue
        pcm[low:high] = part[low - first:high - first]
        coverage[low:high] = True
        end = max(end, high)
    pcm, coverage = pcm[:end], coverage[:end]
    voiced = np.zeros(end, dtype=bool)
    vad.reset()
    needs_reset = False
    for first in range(0, end, VAD_BLOCK):
        last = min(first + VAD_BLOCK, end)
        if np.mean(coverage[first:last]) < MIN_AUDIO_COVERAGE:
            needs_reset = True
            continue
        if needs_reset:
            vad.reset()
            needs_reset = False
        samples = pcm[first:last]
        # Silero requires 512 samples. This padding never enters Emotion2Vec.
        block = samples if len(samples) == VAD_BLOCK else np.pad(samples, (0, VAD_BLOCK - len(samples)))
        if vad(block) >= .50:
            voiced[first:last] = coverage[first:last]
    return pcm, coverage, voiced


def read_faces(path, track, origin, hub, identifier):
    import cv2

    if track is None:
        return [], 0.
    limit = {}
    observations = []
    for frame, _, stamp, _ in video_frames(path, track, origin, lambda: None, limit, MAX_FRAMES, .03):
        if stamp >= MAX_SECONDS:
            break
        height, width = frame.shape[:2]
        if max(height, width) > MAX_FRAME_SIDE:
            ratio = MAX_FRAME_SIDE / max(height, width)
            frame = cv2.resize(frame, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)
            height, width = frame.shape[:2]
        observed = hub.analyze_frame(frame, identifier, stamp, stamp + .001)
        if observed["reason"].startswith(("inference_error", "model_unavailable")):
            raise RuntimeError(f"FER failed on {identifier}: {observed['reason']}")
        box = observed.get("face_box")
        normalized = None if not box else [box[0] / width, box[1] / height, box[2] / width, box[3] / height]
        raw = observed.get("raw_scores") or {}
        scores, uncertain = three_way(raw) if raw and observed["valid"] else (None, None)
        observations.append({"stamp": stamp, "face_count": observed["quality_metrics"].get("face_count", 0),
                             "box": normalized, "scores": scores, "uncertain": uncertain,
                             "quality": observed["quality"], "reason": observed["reason"]})
    return observations, min(float(limit.get("end", 0.)), MAX_SECONDS)


def collect_audio_window(pcm, coverage, voiced, start, end, hub):
    first = round(start * RATE)
    last = round(end * RATE)
    covered = float(np.count_nonzero(coverage[first:last]) / max(1, last - first))
    speech_seconds = float(np.count_nonzero(voiced[first:last]) / RATE)
    info = {"coverage": covered, "voiced_seconds": speech_seconds, "uncertain": None}
    if end - start < MIN_AUDIO_SECONDS or end - start <= 0:
        return None, 0., {**info, "status": "window_too_short"}
    if (covered < MIN_AUDIO_COVERAGE or speech_seconds < MIN_VOICED_SECONDS
            or speech_seconds / (end - start) < MIN_VOICED_FRACTION):
        return None, 0., {**info, "status": "insufficient_voiced_audio"}
    samples = pcm[first:last]
    checked, quality, reason = hub._audio_input(samples, first / RATE, (first + len(samples)) / RATE)
    if reason:
        return None, 0., {**info, "status": reason}
    # The desktop endpoint requires a whole utterance of at least two seconds.
    # Reuse its pinned classifier but pass the original subwindow explicitly.
    with hub._audio_lock:
        evidence = hub._audio_model.generate(input=checked, fs=RATE, granularity="utterance",
                                             extract_embedding=False, cache={})[0]
    probabilities = np.asarray(evidence["scores"], dtype=np.float64).reshape(-1)
    labels = evidence["labels"]
    if (len(labels) != len(probabilities) or not len(labels) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1., atol=.02)):
        raise ValueError("Invalid acoustic classifier output")
    values = dict(zip(labels, map(float, probabilities / probabilities.sum()), strict=True))
    scores, uncertain = three_way(values)
    info = {**info, "uncertain": uncertain, "rms": quality["rms"], "clipping_ratio": quality["clipping_ratio"]}
    if scores is None:
        return None, 0., {**info, "status": "uncertain_acoustic_prediction"}
    reliability = min(1., speech_seconds / 1.5) * min(1., quality["rms"] / .015)
    reliability *= (1. - uncertain) * (1. - quality["clipping_ratio"] / .05)
    return scores, float(max(0., reliability)), {**info, "status": "available"}


def collect_visual_window(frames, continuous):
    usable = [frame for frame in frames if frame["scores"] is not None and frame["quality"] > 0]
    info = {"sampled_frames": len(frames), "usable_frames": len(usable),
            "observed_reasons": dict(Counter(frame["reason"] for frame in frames)), "uncertain": None}
    if any(frame["face_count"] > 1 for frame in frames):
        return None, 0., {**info, "status": "multiple_faces"}
    if not continuous:
        return None, 0., {**info, "status": "discontinuous_face_track"}
    if len(usable) < 2:
        return None, 0., {**info, "status": "insufficient_single_face_frames"}
    weights = [frame["quality"] * (1. - frame["uncertain"]) for frame in usable]
    mass = fsum(weights)
    scores = {label: fsum(frame["scores"][label] * w for frame, w in zip(usable, weights, strict=True)) / mass
              for label in LABELS}
    uncertain = fsum(frame["uncertain"] * w for frame, w in zip(usable, weights, strict=True)) / mass
    return scores, mass / len(frames), {**info, "uncertain": uncertain, "status": "available"}


def capture_windows(path, hub, vad, identifier):
    tracks, origin = media_info(path, want_video=True)
    pcm, coverage, spoken = read_audio(path, tracks.get("audio"), origin, vad)
    frames, video_end = read_faces(path, tracks.get("video"), origin, hub, identifier)
    duration = max(video_end, len(pcm) / RATE)
    if duration <= 0:
        raise ValueError(f"No decoded audio or visual duration: {identifier}")
    boxes = [frame["box"] for frame in frames if frame["face_count"] == 1 and frame["box"] is not None]
    continuum = min((box_iou(left, right) for left, right in zip(boxes, boxes[1:])), default=None)
    continuous = continuum is None or continuum >= MIN_TRACK_IOU
    timestamps = np.linspace(0.0, duration, WINDOW_COUNT + 1).tolist()
    windows = []
    for start, end in zip(timestamps[:-1], timestamps[1:], strict=True):
        inside = [frame for frame in frames if start <= frame["stamp"] < end]
        audio, audio_quality, audio_info = collect_audio_window(pcm, coverage, spoken, start, end, hub)
        visual, visual_quality, visual_info = collect_visual_window(inside, continuous)
        windows.append({"start_s": start, "end_s": end,
                        "audio": audio, "audio_quality": audio_quality, "audio_info": audio_info,
                        "visual": visual, "visual_quality": visual_quality, "visual_info": visual_info})
    return {"duration_s": duration, "face_track_min_iou": continuum, "windows": windows}


def run(args):
    total, selected = inputs(args.roster, args.baseline)
    model_dir = PROJECT / "models"
    release = Path(__file__).resolve().parents[1]
    dependencies = (args.roster, args.baseline, Path(__file__), model_dir / "manifest.json", model_dir / VAD_PATH,
                    *(release / "emotion_assistant" / f"{name}.py"
                      for name in ("models", "evidence", "capture", "file_tracks", "temporal_neutral_guard")))
    description = {"version": VERSION, "models": {name: VERSIONS[name] for name in ("audio", "face", "visual")},
                   "device": args.device, "window_count": WINDOW_COUNT, "originals": total,
                   "eligible_originals": len(selected), "transcript": "empty / no recognition",
                   "files": {str(path.resolve()): hash_file(path) for path in dependencies}}
    receipt = {"id": json_hash(description), "protocol": description}
    output, protocol = args.output / "predictions.jsonl", args.output / "identity.json"

    def verify_receipt():
        if protocol.exists() and json.loads(protocol.read_bytes()) != receipt:
            raise ValueError("Cannot resume temporal evidence after changing the roster, code, or model")
        if output.exists() and not protocol.exists():
            raise ValueError("Missing temporal evidence receipt")

    if args.preflight:
        verify_receipt()
        done, torn = checkpoint(output, selected, receipt["id"])
        pending = [row for key, row in selected.items() if key not in done][:args.limit]
        for row in pending:
            checked_media(row)
        print(json.dumps({"originals": total, "eligible": len(selected), "completed": len(done),
                          "verified_pending": len(pending), "partial_line": torn, "run_id": receipt["id"]}), flush=True)
        return

    with cache_lock(output):
        verify_receipt()
        if not protocol.exists():
            atomic_json(protocol, receipt)
        done, _ = checkpoint(output, selected, receipt["id"], repair=True)
        pending = [row for key, row in selected.items() if key not in done][:args.limit]
        print(f"Temporal evidence {len(done)}/{len(selected)} eligible of {total} originals; {len(pending)} scheduled",
              flush=True)
        if not pending:
            return
        import cv2
        import torch
        from emotion_assistant.paths import configure_environment

        configure_environment()
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA temporal capture requires the isolated GPU environment")

        class TemporalHub(ModelHub):
            def _load_funasr(self, folder, required):
                model = super()._load_funasr(folder, required)
                if args.device == "cuda":
                    model.model.to("cuda")
                    model.kwargs["device"] = "cuda"
                return model

        hub = TemporalHub(model_dir, enable_asr=False)
        flags = {**hub.load_visual(), **hub.load_audio_emotion()}
        if not all(flag["ready"] for flag in flags.values()):
            raise RuntimeError(f"Pinned temporal evidence models unavailable: {flags}")
        hub._verify([VAD_PATH])
        vad = SileroVAD(model_dir / VAD_PATH)
        elapsed = []
        for number, row in enumerate(pending, 1):
            started = perf_counter()
            result = capture_windows(checked_media(row), hub, vad, row["id"])
            append_index(output, {**{field: row[field] for field in FIELDS}, "condition": "no_text",
                                  "run_id": receipt["id"], "transcript_sha256": NO_TEXT, **result})
            elapsed.append(perf_counter() - started)
            if number == 1 or number % 8 == 0 or number == len(pending):
                recent = mean(elapsed[-12:])
                print(f"Temporal evidence {len(done) + number}/{len(selected)}; {recent:.2f} s/clip recently; "
                      f"scheduled ETA {(len(pending) - number) * recent:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Clip limit must be positive")
    if any(path.resolve() in {(args.output / output).resolve() for output in ("predictions.jsonl", "identity.json")}
           for path in (args.roster, args.baseline)):
        parser.error("Choose an output directory that does not overwrite input files")
    run(args)


if __name__ == "__main__":
    main()

