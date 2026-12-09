"""Resident Qwen2.5-Omni reviewer for existing, masked Light-MER evidence."""

import argparse
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys
from time import monotonic
from zipfile import BadZipFile, ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emotion_assistant.paths import RUNTIME, configure_environment
from scripts.chsims_omni_teacher import MODEL, OmniTeacher


DEFAULT_MODEL_DIR = RUNTIME / "chsims-teacher/omni-3b"
MAX_FRAMES = 4
IMAGE_EDGE = 224
MAX_AUDIO_SAMPLES = 8 * 16_000
MAX_TRANSCRIPT_CHARS = 320
MAX_TRANSCRIPT_TOKENS = 128
MAX_EVIDENCE_BYTES = 24 * 1024 * 1024
MEMBERS = {"frames.npy", "audio.npy", "transcript.npy"}
LABELS = {"negative", "neutral", "positive"}


def balanced_question(_view, evidence):
    available = {"text": "台词文字", "audio": "声音语气", "video": "表情画面"}
    if not evidence or not evidence <= available.keys():
        raise ValueError("Invalid evidence for balanced prompt")
    sources = "、".join(name for key, name in available.items() if key in evidence)
    return (f"依据实际提供的{sources}，判断主要说话人的整体表达。"
            "A 负向：可以辨认出不满、担忧、厌恶或悲伤等负向态度。"
            "B 中性：可以辨认出事实陈述或客观说明，且没有明确的正向或负向态度。"
            "C 正向：可以辨认出认可、欣慰、欣赏或喜悦等正向态度。"
            "D 证据不足：可用线索太弱、含混或有明显冲突，无法支持一个判断。"
            "只输出一个选项字母。")


def load_evidence(path):
    """Load a bounded NPZ from the caller; missing evidence stays missing."""
    if path.stat().st_size > MAX_EVIDENCE_BYTES:
        raise ValueError("Reviewer evidence exceeds the size limit")
    with path.open("rb") as stream:
        with ZipFile(stream) as zip_file:
            members = zip_file.infolist()
            names = {member.filename for member in members}
            if (not names <= MEMBERS or len(names) != len(members)
                    or sum(member.file_size for member in members) > MAX_EVIDENCE_BYTES):
                raise ValueError("Invalid reviewer evidence archive")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as payload:
            items = {}
            if "transcript" in payload:
                text = payload["transcript"]
                if text.ndim != 0 or text.dtype.kind != "U":
                    raise ValueError("Expected a scalar Unicode transcript")
                if value := text.item().strip()[:MAX_TRANSCRIPT_CHARS]:
                    items["text"] = value
            if "audio" in payload:
                audio = payload["audio"]
                if audio.ndim != 1 or audio.dtype != np.float32:
                    raise ValueError("Expected mono 16 kHz float32 audio")
                start = max(0, (len(audio) - MAX_AUDIO_SAMPLES) // 2)
                limited = audio[start:start + MAX_AUDIO_SAMPLES]
                if len(limited):
                    if not np.isfinite(limited).all():
                        raise ValueError("Nonfinite reviewer audio")
                    items["audio"] = np.ascontiguousarray(limited)
            if "frames" in payload:
                frames = payload["frames"]
                if (frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8
                        or not all(0 < edge <= 2048 for edge in frames.shape[1:3])):
                    raise ValueError("Expected uint8 RGB video frames")
                if len(frames):
                    selected = frames[np.linspace(0, len(frames) - 1, min(MAX_FRAMES, len(frames)), dtype=int)]
                    if selected.shape[1:3] != (IMAGE_EDGE, IMAGE_EDGE):
                        from PIL import Image

                        selected = np.stack([np.asarray(Image.fromarray(frame).resize(
                            (IMAGE_EDGE, IMAGE_EDGE), Image.Resampling.BILINEAR)) for frame in selected])
                    items["video"] = np.ascontiguousarray(selected)
    return items


def score_evidence(teacher, path, deadline, question_builder=None):
    if monotonic() >= deadline:
        return {"status": "timeout", "label": None}
    prepared = load_evidence(path)
    if not prepared:
        return {"status": "abstain", "label": None, "seen": []}
    if "text" in prepared:
        tokenizer = teacher.processor.tokenizer
        ids = tokenizer.encode(prepared["text"], add_special_tokens=False)
        if len(ids) > MAX_TRANSCRIPT_TOKENS:
            prepared["text"] = tokenizer.decode(ids[:MAX_TRANSCRIPT_TOKENS], skip_special_tokens=True).strip()
            if not prepared["text"]:
                del prepared["text"]
    if not prepared:
        return {"status": "abstain", "label": None, "seen": []}
    if monotonic() >= deadline:
        return {"status": "timeout", "label": None}
    options = {"question_builder": question_builder} if question_builder is not None else {}
    result = teacher.score("full", [prepared], **options)[0]
    if monotonic() >= deadline:
        return {"status": "timeout", "label": None}
    label = result["label"]
    seen = sorted("visual" if name == "video" else name for name in result["seen"])
    return {**result, "label": label if label in LABELS else None,
            "status": "ok" if label in LABELS else "abstain", "seen": seen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    output = sys.stdout
    question_builder = balanced_question if args.balanced else None

    def send(message):
        print(json.dumps(message, allow_nan=False), file=output, flush=True)

    try:
        with redirect_stdout(sys.stderr):
            configure_environment()
            teacher = OmniTeacher(args.model_dir)
            teacher.score("full", [{"video": np.zeros((4, IMAGE_EDGE, IMAGE_EDGE, 3), dtype=np.uint8),
                                    "audio": np.zeros(16_000, dtype=np.float32), "text": "预热"}],
                          question_builder=question_builder)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        send({"kind": "error", "error_type": type(exc).__name__})
        return 1
    send({"kind": "ready", "model": MODEL})
    for line in sys.stdin:
        started = monotonic()
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["id"]
            deadline = float(request["deadline"])
            if not isinstance(request_id, str) or not math.isfinite(deadline):
                raise ValueError("Invalid reviewer request")
            with redirect_stdout(sys.stderr):
                result = score_evidence(teacher, Path(request["evidence"]), deadline, question_builder)
        except (ImportError, KeyError, OSError, TypeError, ValueError, RuntimeError, BadZipFile) as exc:
            result = {"status": "error", "label": None, "error_type": type(exc).__name__}
        send({"id": request_id, **result, "worker_seconds": monotonic() - started})
    return 0


if __name__ == "__main__":
    sys.exit(main())
