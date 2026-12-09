"""Freeze source-separated CH-SIMS v2 modality labels and capture raw no-text evidence."""

import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from math import isfinite
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import perf_counter

from emotion_assistant.active_speaker_sync import ActiveSpeakerSync
from scripts import capture_speaker_temporal_evidence as speaker
from scripts import capture_temporal_neutral_guard_evidence as temporal


VERSION = "chsims-v2-dual-expert-capture-v1"


def sign(value):
    if not isfinite(value) or not -1 <= value <= 1:
        raise ValueError("Invalid CH-SIMS v2 valence label")
    return "negative" if value < 0 else "positive" if value > 0 else "neutral"


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, newline="\n", delete=False) as handle:
        temp = Path(handle.name)
        for row in rows:
            json.dump(row, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def stratified(candidates, n, seen_hashes, seed):
    rng = Random(seed)
    candidates = sorted(candidates, key=lambda row: row["id"])
    rng.shuffle(candidates)
    by_pair = defaultdict(lambda: defaultdict(deque))
    for row in candidates:
        by_pair[row["truth_audio"], row["truth_visual"]][row["truth"]].append(row)
    pairs = list(sorted(by_pair))
    rng.shuffle(pairs)
    labels = {pair: deque(sorted(by_pair[pair])) for pair in pairs}
    result = []
    while pairs and len(result) < n:
        remaining = []
        for pair in pairs:
            groups = labels[pair]
            while groups:
                label = groups.popleft()
                row = by_pair[pair][label].popleft()
                if by_pair[pair][label]:
                    groups.append(label)
                digest = temporal.hash_file(Path(row["media"]))
                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    result.append({**row, "sha256": digest})
                    break
            if groups:
                remaining.append(pair)
            if len(result) == n:
                break
        pairs = remaining
    if len(result) != n:
        raise ValueError(f"Expected {n} unique media in stratified roster, found {len(result)}")
    return result


def prepare(args):
    metadata = args.dataset / "meta.csv"
    blocked_sources, blocked_hashes = set(), set()
    for path in args.exclude:
        for row in temporal.rows(path):
            blocked_hashes.add(row["sha256"])
            if row["dataset"] == "chsims":
                blocked_sources.add(row["source"])
    groups = {"train": [], "valid": []}
    missing = Counter()
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            split, source = raw["mode"], raw["video_id"]
            if split not in groups or source in blocked_sources:
                continue
            clip = raw["clip_id"]
            media = (args.dataset / "Raw" / source / f"{clip}.mp4").resolve()
            if not media.is_file():
                missing[split] += 1
                continue
            values = {field: float(raw[label]) for field, label in
                      (("truth", "label"), ("truth_audio", "label_A"), ("truth_visual", "label_V"))}
            groups[split].append({"dataset": "chsims", "split": split, "id": f"{source}/{clip}", "source": source,
                                  "media": str(media), "condition": "no_text", "transcript_sha256": temporal.NO_TEXT,
                                  **{field: sign(value) for field, value in values.items()}, "annotation_values": values})
    valid_groups = defaultdict(list)
    for row in groups["valid"]:
        valid_groups[row["source"]].append(row)
    valid_sources = sorted(valid_groups)
    Random(args.seed).shuffle(valid_sources)
    valid_pool = []
    for i, source in enumerate(valid_sources):
        valid_pool.extend(valid_groups[source])
        if i >= 23 and len(valid_pool) >= args.valid * 1.8:
            break
    seen = set(blocked_hashes)
    valid = stratified(valid_pool, args.valid, seen, args.seed + 1)
    valid_sources = {row["source"] for row in valid}
    train_pool = [row for row in groups["train"] if row["source"] not in valid_sources]
    train = stratified(train_pool, args.train, seen, args.seed + 2)
    protocol = {"version": VERSION, "seed": args.seed, "label_rule": "exact zero neutral; sign otherwise",
                "metadata": str(metadata.resolve()), "metadata_sha256": temporal.hash_file(metadata),
                "excluded_input_sha256": {str(path.resolve()): temporal.hash_file(path) for path in args.exclude},
                "excluded_chsims_sources": sorted(blocked_sources), "missing_by_split": dict(missing), "splits": {}}
    for split, rows in (("train", train), ("valid", valid)):
        path = args.output / f"chsims-{split}-roster.jsonl"
        if path.exists():
            raise ValueError(f"Refusing to regenerate frozen roster: {path}")
        save_rows(path, rows)
        protocol["splits"][split] = {
            "n": len(rows), "sources": sorted({row["source"] for row in rows}), "roster_sha256": temporal.hash_file(path),
            "counts": {field: dict(Counter(row[field] for row in rows)) for field in ("truth", "truth_audio", "truth_visual")},
            "audio_neutral_visual_negative": sum(row["truth_audio"] == "neutral" and row["truth_visual"] == "negative"
                                                 for row in rows),
        }
    temporal.atomic_json(args.output / "chsims-roster-receipt.json", protocol)
    print({name: {"n": details["n"], "source_groups": len(details["sources"]),
                  "audio_neutral_visual_negative": details["audio_neutral_visual_negative"]}
           for name, details in protocol["splits"].items()})


def capture(path, hub, vad, asd, identifier):
    streams, origin = temporal.media_info(path, want_video=True)
    video = streams.get("video")
    pcm, coverage, voiced = temporal.read_audio(path, streams.get("audio"), origin, vad)
    end = {}
    if video is not None:
        for _ in temporal.video_frames(path, video, origin, lambda: None, end,
                                       temporal.MAX_FRAMES, .03, include_pixels=False):
            pass
    duration = max(min(end.get("end", 0.), temporal.MAX_SECONDS), len(pcm) / temporal.RATE)
    if duration == 0:
        raise ValueError("Media contains no usable duration")
    windows = []
    for i in range(temporal.WINDOW_COUNT):
        start, end = i * duration / temporal.WINDOW_COUNT, (i + 1) * duration / temporal.WINDOW_COUNT
        audio, quality, info = temporal.collect_audio_window(pcm, coverage, voiced, start, end, hub)
        windows.append({"start_s": start, "end_s": end, "audio": audio, "audio_quality": quality, "audio_info": info})
    tracks = speaker.make_tracks(path, video, origin, duration, hub._detector) if video is not None else []
    chosen, reason = speaker.score_tracks(tracks, pcm, coverage, voiced, asd)
    return {"duration_s": duration, "face_track_min_iou": None,
            "windows": speaker.visual_windows(path, video, origin, windows, chosen, hub, identifier),
            "speaker_sync": {"status": "confirmed" if chosen else "inconclusive", "method": speaker.METHOD,
                             "reason": reason, "confirmed_track": chosen.id if chosen else None,
                             "qualified_frames": len(chosen.speaking) if chosen else 0,
                             "tracks": [{"id": track.id, "qualified_frames": len(track.speaking)}
                                        for track in tracks if len(track.faces) >= speaker.MIN_SEGMENT]}}


def completed(path, expected, receipt, *, repair=False):
    found = {}
    if not path.exists():
        return found
    position = 0
    for line in path.read_bytes().splitlines(keepends=True):
        if not line.endswith(b"\n"):
            if not repair:
                raise ValueError(f"Torn feature row in {path}")
            with path.open("r+b") as handle:
                handle.truncate(position)
            break
        position += len(line)
        row = json.loads(line)
        key = row["id"]
        if key in found or key not in expected or row["run_id"] != receipt["id"] or any(
                row[field] != value for field, value in expected[key].items()):
            raise ValueError(f"Existing feature row does not match its frozen source: {key}")
        found[key] = row
    return found


def run(args):
    directory = args.output
    roster_path = directory / f"chsims-{args.split}-roster.jsonl"
    roster = list(temporal.rows(roster_path))
    model_dir = temporal.PROJECT / "models"
    release = Path(__file__).resolve().parents[1]
    inputs = (roster_path, directory / "chsims-roster-receipt.json", Path(__file__), Path(temporal.__file__),
              Path(speaker.__file__), release / "emotion_assistant/active_speaker_sync.py",
              release / "emotion_assistant/models.py", model_dir / "manifest.json", model_dir / temporal.VAD_PATH,
              model_dir / "visual/face_detection_yunet_2023mar.onnx", model_dir / "visual/enet_b0_8_best_afew.onnx",
              args.asd / "weight/pretrain_AVA.model")
    protocol = {"version": VERSION, "split": args.split, "n": len(roster), "device": args.device, "shards": args.shards,
                "method": speaker.METHOD, "inputs_sha256": {str(path.resolve()): temporal.hash_file(path) for path in inputs}}
    receipt = {"id": temporal.json_hash(protocol), "protocol": protocol}
    receipt_path = directory / f"chsims-{args.split}-feature-receipt.json"
    if not receipt_path.exists():
        temporal.atomic_json(receipt_path, receipt)
    if json.loads(receipt_path.read_bytes()) != receipt:
        raise ValueError("Capture receipt changed. Use the original roster, code, device and shard count.")
    shards = [directory / f"chsims-{args.split}-features-part-{i:02d}-of-{args.shards:02d}.jsonl"
              for i in range(args.shards)]
    if args.combine:
        result = {}
        for i, path in enumerate(shards):
            expected = {row["id"]: row for row in roster[i::args.shards]}
            found = completed(path, expected, receipt)
            if found.keys() != expected.keys():
                raise ValueError(f"Shard {i} is incomplete: {len(found)}/{len(expected)}")
            result.update(found)
        save_rows(directory / f"chsims-{args.split}-features.jsonl", (result[row["id"]] for row in roster))
        print(f"{args.split}: combined {len(result)}/{len(roster)} raw evidence rows.", flush=True)
        return
    import av
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    class TemporalHub(temporal.ModelHub):
        def _load_funasr(self, folder, required):
            model = super()._load_funasr(folder, required)
            if args.device == "cuda":
                model.model.to("cuda")
                model.kwargs["device"] = "cuda"
            return model

    path = shards[args.shard]
    expected = {row["id"]: row for row in roster[args.shard::args.shards]}
    with temporal.cache_lock(path):
        done = completed(path, expected, receipt, repair=True)
        if done.keys() == expected.keys():
            return
        hub = TemporalHub(model_dir, enable_asr=False)
        flags = {**hub.load_visual(), **hub.load_audio_emotion()}
        if not all(flag["ready"] for flag in flags.values()):
            raise RuntimeError(f"Missing pinned temporal evidence models: {flags}")
        hub._verify([temporal.VAD_PATH])
        vad = temporal.SileroVAD(model_dir / temporal.VAD_PATH)
        asd = ActiveSpeakerSync(args.asd, args.device)
        started = perf_counter()
        for i, (key, row) in enumerate(((key, row) for key, row in expected.items() if key not in done), 1):
            source = temporal.checked_media(row)
            try:
                evidence = {"media_status": "decoded", **capture(source, hub, vad, asd, key)}
            except av.FFmpegError as error:
                evidence = {"media_status": "decode_failed", "error": str(error), "duration_s": 0.,
                            "face_track_min_iou": None, "windows": [],
                            "speaker_sync": {"status": "inconclusive", "reason": "decode_failed"}}
            temporal.append_index(path, {**row, **evidence, "run_id": receipt["id"]})
            if i == 1 or i % 10 == 0 or i + len(done) == len(expected):
                print(f"{args.split} shard {args.shard}: {i + len(done)}/{len(expected)}, "
                      f"{(perf_counter() - started) / i:.2f} s/clip", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    roster = subparsers.add_parser("prepare")
    roster.add_argument("--dataset", type=Path, required=True)
    roster.add_argument("--output", type=Path, required=True)
    roster.add_argument("--exclude", type=Path, action="append", required=True)
    roster.add_argument("--train", type=int, default=420)
    roster.add_argument("--valid", type=int, default=108)
    roster.add_argument("--seed", type=int, default=20261205)
    extraction = subparsers.add_parser("capture")
    extraction.add_argument("--output", type=Path, required=True)
    extraction.add_argument("--split", choices=("train", "valid"), required=True)
    extraction.add_argument("--asd", type=Path, required=True)
    extraction.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    extraction.add_argument("--shards", type=int, default=1)
    extraction.add_argument("--shard", type=int, default=0)
    extraction.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        if not 0 <= args.shard < args.shards:
            parser.error("Shard must be between zero and shards-1")
        run(args)


if __name__ == "__main__":
    main()
