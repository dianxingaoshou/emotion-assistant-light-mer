"""Keep visual evidence only for a verified, audio-free utterance-to-face link."""

import argparse
from collections import Counter, defaultdict
import json
from math import isclose, isfinite
from pathlib import Path

from emotion_assistant.models import VISUAL_LABELS, _canonical

from scripts.capture_light_mer_modal_contribution import (
    FIELDS, PROJECT, clip_key, hash_file, original_reference, text_hash,
)
from scripts.capture_text_visual_repair_evidence import (
    box_iou, collect_rosters, observe_frames, temporal_summary,
)
from scripts.evaluate_modal_contribution import rows, write_atomic


METHODS = {"author_silent_utterance_face_track", "independent_silent_utterance_face_annotation"}
TIMESTAMP_TOLERANCE_S = 0.04
MIN_MATCH_IOU = 0.70


def _finite_number(value):
    return type(value) in (float, int) and isfinite(value)


def _valid_box(box):
    if not isinstance(box, list) or len(box) != 4 or not all(_finite_number(v) for v in box):
        return False
    x, y, width, height = box
    return 0 <= x < 1 and 0 <= y < 1 and 0 < width <= 1 - x + 1e-6 and 0 < height <= 1 - y + 1e-6


def load_verified_tracks(path, clips):
    verified = {}
    if path is None:
        return verified
    for row in rows(path):
        key = clip_key(row)
        original = clips.get(key)
        if (original is None or key in verified or row.get("sha256") != original["sha256"]
                or row.get("transcript_sha256") != text_hash(original_reference(original))):
            raise ValueError(f"Verified speaker annotations do not match original and transcript: {key}")
        provenance = row.get("verification_source")
        if (row.get("method") not in METHODS or row.get("audio_used") is not False
                or not isinstance(provenance, str) or not provenance.strip()):
            raise ValueError(f"Speaker annotation lacks documented silent visual grounding: {key}")
        samples = row.get("samples")
        if not isinstance(samples, list) or len(samples) < 3:
            raise ValueError(f"Speaker annotation has insufficient frame samples: {key}")
        previous = -1.0
        for sample in samples:
            if not isinstance(sample, dict):
                raise ValueError(f"Invalid speaker annotation sample: {key}")
            timestamp = sample.get("time_s")
            if not _finite_number(timestamp) or timestamp < 0 or timestamp <= previous:
                raise ValueError(f"Speaker annotation times must be ordered and nonnegative: {key}")
            if not _valid_box(sample.get("face_box")):
                raise ValueError(f"Invalid speaker annotation face geometry: {key}")
            previous = timestamp
        verified[key] = row
    return verified


def certify_visual(frames, track):
    if track is None:
        return None, 0.0, "no_verified_track", 0
    claims = defaultdict(list)
    for frame in frames:
        if (frame["face_count"] != 1 or not _valid_box(frame["face_box"]) or not frame["decision_eligible"]
                or frame["raw_scores"] is None or frame["quality"] <= 0.0):
            continue
        candidates = [
            sample for sample in track["samples"]
            if abs(sample["time_s"] - frame["time_s"]) <= TIMESTAMP_TOLERANCE_S
            and box_iou(sample["face_box"], frame["face_box"]) >= MIN_MATCH_IOU
        ]
        if len(candidates) == 1:
            claims[candidates[0]["time_s"]].append(frame)
    matches = [claim[0] for claim in claims.values() if len(claim) == 1]
    features, quality, details = temporal_summary(matches)
    if features is None:
        return None, 0.0, details["status"], len(matches)
    return features, quality * len(matches) / len(frames), "verified_target_speaker", len(matches)


def expression_cue(features):
    if features is None:
        return None
    means = dict(zip(VISUAL_LABELS, features[:len(VISUAL_LABELS)], strict=True))
    distribution = _canonical(means)
    highest = max(distribution.values())
    best = [label for label, score in distribution.items() if isclose(score, highest, abs_tol=1e-8)]
    return best[0] if len(best) == 1 and best[0] != "uncertain" else None


def capture(args):
    clips = collect_rosters(args.roster)
    tracks = load_verified_tracks(args.verified_tracks, clips)
    inputs = {path.resolve() for path in args.roster}
    if args.verified_tracks is not None:
        inputs.add(args.verified_tracks.resolve())
    if args.output.resolve() in inputs or args.report.resolve() in inputs | {args.output.resolve()}:
        raise ValueError("Speaker witness outputs must be distinct from inputs and each other")
    hub = None
    if tracks:
        import cv2
        from emotion_assistant.models import ModelHub

        cv2.setNumThreads(1)
        hub = ModelHub(PROJECT / "models", enable_asr=False)
        if not all(item["ready"] for item in hub.load_visual().values()):
            raise RuntimeError("Could not load visual models for speaker-verified tracks")
    result = []
    for key, original in clips.items():
        path = Path(original["media"]).resolve(strict=True)
        if hash_file(path) != original["sha256"]:
            raise ValueError(f"Original media checksum mismatch: {key}")
        track = tracks.get(key)
        frames = observe_frames(path, hub, original["id"])[2].get("frames", []) if track is not None else []
        features, quality, status, match_count = certify_visual(frames, track)
        result.append({
            **{field: original[field] for field in FIELDS},
            "condition": "no_audio", "transcript_sha256": text_hash(original_reference(original)),
            "speaker_confirmed": features is not None, "speaker_status": status,
            "verification_source": track["verification_source"] if track is not None else None,
            "matched_frames": match_count, "label": expression_cue(features),
            "visual": features, "visual_quality": quality,
        })
    summary = {
        "n": len(result), "verification_method": "exact_original_and_transcript_with_verified_silent_face_track",
        "speaker_confirmed": sum(row["speaker_confirmed"] for row in result),
        "status": dict(Counter(row["speaker_status"] for row in result)),
        "verified_tracks_sha256": hash_file(args.verified_tracks) if args.verified_tracks is not None else None,
        "inputs": {str(path): hash_file(path) for path in sorted(inputs)},
        "capture_code_sha256": hash_file(Path(__file__)),
    }
    write_atomic(args.output, result, lines=True)
    write_atomic(args.report, summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, action="append", required=True)
    parser.add_argument("--verified-tracks", type=Path, help="Independently verified audio-free face annotations in JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
