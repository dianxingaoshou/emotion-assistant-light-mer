"""Replace the temporal FER windows with evidence from a synchronized face track."""

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from math import fsum
from pathlib import Path
from time import perf_counter

import numpy as np

from emotion_assistant.active_speaker_sync import ActiveSpeakerSync, prepare_face
from scripts import capture_temporal_neutral_guard_evidence as old


VERSION = "speaker-temporal-evidence-v1"
METHOD = "LR-ASD AVA / unique synchronized face track"
FPS = 25
STEP = old.RATE // FPS
MAX_DETECTION_SIDE = 640
MIN_IOU = .35
MIN_FACE_PIXELS = 24
MIN_SEGMENT = 10
MIN_SPEAKING_POSTERIOR = .80
MIN_VOICED_FRACTION = .50
MIN_RUN = 5
MIN_TRACK_FRAMES = 8
MIN_COMPETITOR_RATIO = 1.40
MAX_FER_PER_WINDOW = 4


@dataclass
class FaceSample:
    time: float
    index: int
    box: tuple
    pixels: np.ndarray
    frame_index: int


@dataclass
class Track:
    id: int
    faces: dict = field(default_factory=dict)
    speaking: dict = field(default_factory=dict)


def grid_frames(path, video, origin, duration):
    """Resample on the shared media clock. Prefer the original nearest each grid point."""
    last = None
    for frame, raw_index, time, _ in old.video_frames(path, video, origin, lambda: None, {}, 4001, .001):
        if time >= duration:
            break
        index = round(time * FPS)
        error = abs(time - index / FPS)
        if last is not None and last[0] != index:
            yield last[1:]
            last = None
        if last is None or error < last[1]:
            last = index, error, index, time, raw_index, frame
    if last is not None:
        yield last[1:]


def face_samples(detector, frame, index, time, frame_index):
    import cv2

    height, width = frame.shape[:2]
    scale = min(1., MAX_DETECTION_SIDE / max(height, width))
    small = (cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
             if scale < 1 else frame)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = detector.detect(small)
    for face in faces if faces is not None else ():
        x, y, w, h = map(float, face[:4])
        if min(w, h) < MIN_FACE_PIXELS:
            continue
        box = (x / scale, y / scale, w / scale, h / scale)
        a, b, c, d = box
        pixels = prepare_face(frame, (a, b, a + c, b + d))
        if pixels is not None:
            yield FaceSample(time, index, box, pixels, frame_index)


def make_tracks(path, video, origin, duration, detector):
    tracks, active = [], []
    for _, index, time, raw_index, frame in grid_frames(path, video, origin, duration):
        detections = list(face_samples(detector, frame, index, time, raw_index))
        active = [(track, face) for track, face in active if index - face.index <= 2]
        overlaps = [[old.box_iou(face.box, found.box) for found in detections] for _, face in active]
        candidates = []
        for i, values in enumerate(overlaps):
            for j, overlap in enumerate(values):
                if overlap < MIN_IOU:
                    continue
                next_for_track = max((value for k, value in enumerate(values) if k != j), default=0.)
                next_for_face = max((row[j] for k, row in enumerate(overlaps) if k != i), default=0.)
                if overlap >= max(next_for_track, next_for_face) + .05:
                    candidates.append((i, j))
        matched = set()
        for i, j in candidates:
            track, found = active[i][0], detections[j]
            track.faces[index] = found
            active[i] = track, found
            matched.add(j)
        for j, found in enumerate(detections):
            if j not in matched:
                track = Track(len(tracks), {index: found})
                tracks.append(track)
                active.append((track, found))
    return tracks


def contiguous_runs(indices, min_length, max_gap=1):
    run = []
    for index in indices:
        if run and index - run[-1] > max_gap:
            if len(run) >= min_length:
                yield run
            run = []
        run.append(index)
    if len(run) >= min_length:
        yield run


def score_tracks(tracks, pcm, coverage, voiced, model):
    # A single missing detection can be interpolated for the network's contiguous
    # input. Interpolated frames never count toward speech confirmation or FER.
    for track in tracks:
        for segment in contiguous_runs(sorted(track.faces), MIN_SEGMENT, max_gap=2):
            first = segment[0]
            end = min(segment[-1] + 1, len(pcm) // STEP)
            if end - first < MIN_SEGMENT:
                continue
            audio = pcm[first * STEP:end * STEP]
            voice_fraction = voiced[first * STEP:end * STEP].reshape(-1, STEP).mean(axis=1)
            covered = coverage[first * STEP:end * STEP].reshape(-1, STEP).mean(axis=1) >= .8
            if np.count_nonzero(covered & (voice_fraction >= MIN_VOICED_FRACTION)) < MIN_RUN:
                continue
            crops = np.stack([track.faces[i if i in track.faces else i - 1].pixels
                              for i in range(first, end)])
            scores = model.score_track(audio, crops)
            for offset, posterior in enumerate(scores):
                index = first + offset
                if (index in track.faces and posterior >= MIN_SPEAKING_POSTERIOR and covered[offset]
                        and voice_fraction[offset] >= MIN_VOICED_FRACTION):
                    track.speaking[index] = float(posterior)

    simultaneous = Counter(index for track in tracks for index in track.speaking)
    for track in tracks:
        unique = [index for index in sorted(track.speaking) if simultaneous[index] == 1]
        selected = {index for span in contiguous_runs(unique, MIN_RUN) for index in span}
        track.speaking = {index: posterior for index, posterior in track.speaking.items() if index in selected}
    ranked = sorted(tracks, key=lambda track: len(track.speaking), reverse=True)
    if not ranked or len(ranked[0].speaking) < MIN_TRACK_FRAMES:
        return None, "insufficient_synchronized_speech"
    if len(ranked) > 1 and len(ranked[0].speaking) < MIN_COMPETITOR_RATIO * len(ranked[1].speaking):
        return None, "multiple_comparable_speakers"
    return ranked[0], "unique_synchronized_speaker"


def score_face(frame, sample, posterior, hub, identifier):
    x, y, w, h = sample.box
    left, top = max(0, round(x - w * .12)), max(0, round(y - h * .12))
    right, bottom = min(frame.shape[1], round(x + w * 1.12)), min(frame.shape[0], round(y + h * 1.12))
    observed = hub.analyze_frame(frame[top:bottom, left:right], identifier, sample.time, sample.time + .001)
    if observed["reason"].startswith(("inference_error", "model_unavailable")):
        raise RuntimeError(f"FER failed on {identifier}: {observed['reason']}")
    box = observed.get("face_box")
    if box is None or old.box_iou(box, (x - left, y - top, w, h)) < .50:
        return None, None, 0., "confirmed_face_box_not_recovered"
    scores, uncertain = old.three_way(observed["raw_scores"]) if observed["valid"] else (None, None)
    return scores, uncertain, float(observed["quality"] * posterior), observed["reason"]


def visual_windows(path, video, origin, windows, selected, hub, identifier):
    by_window, picked = [], {}
    for i, window in enumerate(windows):
        candidates = ([selected.faces[index] for index in sorted(selected.speaking)
                       if window["start_s"] <= selected.faces[index].time < window["end_s"]] if selected else [])
        if len(candidates) > MAX_FER_PER_WINDOW:
            points = np.linspace(0, len(candidates) - 1, MAX_FER_PER_WINDOW).round().astype(int)
            candidates = [candidates[j] for j in points]
        by_window.append(candidates)
        picked.update({sample.frame_index: (i, sample) for sample in candidates})
    observed = [[] for _ in windows]
    if picked:
        for frame, raw_index, _, _ in old.video_frames(path, video, origin, lambda: None, {}, 4001, .001):
            if raw_index in picked:
                i, sample = picked[raw_index]
                observed[i].append(score_face(frame, sample, selected.speaking[sample.index], hub, identifier))
                if raw_index == max(picked):
                    break
        if sum(map(len, observed)) != len(picked):
            raise ValueError(f"Couldn't decode exactly the synchronized FER frames: {identifier}")
    result = []
    for candidates, frames, window in zip(by_window, observed, windows, strict=True):
        usable = [(scores, quality * (1. - uncertain), uncertain)
                  for scores, uncertain, quality, _ in frames if scores is not None and quality > 0.]
        info = {"sampled_frames": len(frames), "usable_frames": len(usable),
                "observed_reasons": dict(Counter(item[3] for item in frames)), "uncertain": None,
                "speaker_track": selected.id if selected else None,
                "speaker_frame_times": [sample.time for sample in candidates],
                "status": "unconfirmed_speaker" if not selected else "insufficient_speaker_fer_frames"}
        scores, quality = None, 0.
        if len(usable) >= 2:
            mass = fsum(item[1] for item in usable)
            scores = {label: fsum(item[0][label] * item[1] for item in usable) / mass for label in old.LABELS}
            info.update(status="available", uncertain=fsum(item[1] * item[2] for item in usable) / mass)
            quality = mass / len(frames)
        result.append({**window, "visual": scores, "visual_quality": quality, "visual_info": info})
    return result


def capture(path, inherited, hub, vad, model, identifier):
    streams, origin = old.media_info(path, want_video=True)
    video = streams.get("video")
    pcm, coverage, voiced = old.read_audio(path, streams.get("audio"), origin, vad)
    tracks = make_tracks(path, video, origin, inherited["duration_s"], hub._detector) if video is not None else []
    selected, reason = score_tracks(tracks, pcm, coverage, voiced, model)
    windows = visual_windows(path, video, origin, inherited["windows"], selected, hub, identifier)
    diagnostics = [{"id": track.id, "frames": len(track.faces), "start_s": min(f.time for f in track.faces.values()),
                    "end_s": max(f.time for f in track.faces.values()), "qualified_frames": len(track.speaking),
                    "speaking_spans_s": [[run[0] / FPS, (run[-1] + 1) / FPS]
                                         for run in contiguous_runs(sorted(track.speaking), MIN_RUN)]}
                   for track in tracks if len(track.faces) >= MIN_SEGMENT]
    return {"duration_s": inherited["duration_s"], "face_track_min_iou": None, "windows": windows,
            "speaker_sync": {"status": "confirmed" if selected else "inconclusive", "method": METHOD,
                             "reason": reason, "confirmed_track": selected.id if selected else None,
                             "qualified_frames": len(selected.speaking) if selected else 0, "tracks": diagnostics}}


def run(args):
    total, selected = old.inputs(args.roster, args.baseline)
    old_identity = args.temporal_predictions.parent / "identity.json"
    prior = json.loads(old_identity.read_bytes())
    inherited, torn = old.checkpoint(args.temporal_predictions, selected, prior["id"])
    if torn or inherited.keys() != selected.keys() or prior["id"] != old.json_hash(prior["protocol"]):
        raise ValueError("Prior temporal evidence is incomplete or invalid")
    model_dir = old.PROJECT / "models"
    release = Path(__file__).resolve().parents[1]
    pinned = (args.roster, args.baseline, args.temporal_predictions, old_identity, Path(__file__),
              model_dir / "manifest.json", model_dir / old.VAD_PATH,
              model_dir / "visual/face_detection_yunet_2023mar.onnx", model_dir / "visual/enet_b0_8_best_afew.onnx",
              Path(old.__file__), release / "emotion_assistant/models.py",
              release / "emotion_assistant/active_speaker_sync.py",
              args.asd_source / "weight/pretrain_AVA.model")
    protocol = {"version": VERSION, "method": METHOD, "device": args.device, "originals": total,
                "eligible_originals": len(selected), "transcript": "empty / no recognition",
                "files": {str(path.resolve()): old.hash_file(path) for path in pinned}}
    receipt = {"id": old.json_hash(protocol), "protocol": protocol}
    output, identity_path = args.output / "predictions.jsonl", args.output / "identity.json"
    with old.cache_lock(output):
        if identity_path.exists() and json.loads(identity_path.read_bytes()) != receipt:
            raise ValueError("Cannot resume after changing speaker capture inputs")
        if output.exists() and not identity_path.exists():
            raise ValueError("Speaker evidence receipt is missing")
        if not identity_path.exists():
            old.atomic_json(identity_path, receipt)
        committed, _ = old.checkpoint(output, selected, receipt["id"], repair=True)
        pending = [row for key, row in selected.items() if key not in committed][:args.limit]
        print(f"Synchronized speaker evidence {len(committed)}/{len(selected)}; scheduled {len(pending)}", flush=True)
        if not pending:
            return
        import cv2
        import torch

        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        model = ActiveSpeakerSync(args.asd_source, args.device)
        hub = old.ModelHub(model_dir, enable_asr=False)
        visual = hub.load_visual()
        if not all(item["ready"] for item in visual.values()):
            raise RuntimeError(f"Pinned FER is unavailable: {visual}")
        hub._verify([old.VAD_PATH])
        vad = old.SileroVAD(model_dir / old.VAD_PATH)
        started = perf_counter()
        for i, row in enumerate(pending, 1):
            payload = capture(old.checked_media(row), inherited[old.clip_key(row)], hub, vad, model, row["id"])
            old.append_index(output, {**{field: row[field] for field in old.FIELDS}, "condition": "no_text",
                                       "run_id": receipt["id"], "transcript_sha256": old.NO_TEXT, **payload})
            if i == 1 or i % 8 == 0 or i == len(pending):
                print(f"Synchronized speaker evidence {len(committed)+i}/{len(selected)}; "
                      f"{(perf_counter()-started)/i:.2f} s/clip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("roster", "baseline", "temporal-predictions", "asd-source", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
