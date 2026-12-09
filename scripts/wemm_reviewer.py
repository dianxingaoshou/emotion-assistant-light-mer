"""Experimental WeMM reviewer for the masked Light-MER evidence."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.chsims_teacher_data import FRAME_PERIOD, MAX_FRAMES, MAX_SECONDS
from scripts.light_mer_omni_worker import MAX_TRANSCRIPT_CHARS, balanced_question, load_evidence


MODEL_ID = "tencent/WeMM-Video-4B"
MODEL_REVISION = "32a0597916f38cb781812cb42f319ac968778cd0"
CHOICES = ("negative", "neutral", "positive", "abstain")
ORIGINAL_PROMPT = "original"
POSITIVE_FIRST_PROMPT = "positive_first"
PROMPT_ORDERS = (ORIGINAL_PROMPT, POSITIVE_FIRST_PROMPT)
CONDITION_EVIDENCE = {
    "complete": frozenset(("video", "audio", "text")),
    "no_visual": frozenset(("audio", "text")),
    "no_audio": frozenset(("video", "text")),
    "no_text": frozenset(("video", "audio")),
}
VIDEO_PIXELS = 262_144


def _frame_archive(frames):
    from PIL import Image

    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for index, frame in enumerate(frames):
            png = BytesIO()
            Image.fromarray(frame, mode="RGB").save(png, format="PNG")
            archive.writestr(f"{index:03d}.png", png.getvalue())
    return data.getvalue()


def _question(evidence, prompt_order):
    question = balanced_question("full", frozenset(evidence))
    if prompt_order == ORIGINAL_PROMPT:
        return question
    if prompt_order != POSITIVE_FIRST_PROMPT:
        raise ValueError(f"Unknown WeMM option order: {prompt_order}")
    negative, neutral, positive, abstain = (
        question.index(prefix) for prefix in ("A 负向：", "B 中性：", "C 正向：", "D 证据不足：")
    )
    return (
        question[:negative] + question[positive:abstain] + question[neutral:positive]
        + question[negative:neutral] + question[abstain:]
    )


def _messages(evidence, frame_rate, prompt_order=ORIGINAL_PROMPT):
    from emotion_assistant.file_tracks import RATE

    parts = []
    if "video" in evidence:
        frames = evidence["video"]
        item = {
            "type": "video",
            "video": _frame_archive(frames),
            "fps": frame_rate,
            "num_frames": len(frames),
            "max_frames": MAX_FRAMES,
            "total_pixels": VIDEO_PIXELS,
        }
        if "audio" in evidence:
            item.update(type="video_audio", audio=(evidence["audio"], RATE))
        parts.append(item)
    elif "audio" in evidence:
        parts.append({"type": "audio", "audio": (evidence["audio"], RATE)})

    question = _question(evidence, prompt_order)
    if "text" in evidence:
        transcript = evidence["text"][:MAX_TRANSCRIPT_CHARS].replace("<", "＜").replace(">", "＞")
        question += f"\n台词文字：『{transcript}』"
    parts.append({"type": "text", "text": question})
    return [
        {"role": "system", "content": "你评估中文短片中可观察的表达。"},
        {"role": "user", "content": parts},
    ]


class WemmReviewer:
    """Keep a pinned WeMM model resident and return comparable label scores."""

    def __init__(self, model_path, device="cuda:0", *, prompt_order=POSITIVE_FIRST_PROMPT):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if prompt_order not in PROMPT_ORDERS:
            raise ValueError(f"Unknown WeMM option order: {prompt_order}")
        self.prompt_order = prompt_order
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        folder = Path(model_path).resolve(strict=True)
        options = {"local_files_only": True, "trust_remote_code": True}
        self.processor = AutoProcessor.from_pretrained(folder, **options)
        self.model = AutoModelForImageTextToText.from_pretrained(
            folder, dtype=self.dtype, device_map={"": str(self.device)},
            attn_implementation="sdpa", **options,
        ).eval()
        ids = [self.processor.tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"]
        if any(len(tokens) != 1 for tokens in ids) or len(set(sum(ids, []))) != len(CHOICES):
            raise ValueError("WeMM option labels must map to four distinct single tokens")
        self.choice_ids = [tokens[0] for tokens in ids]
        self._asr = None
        self._detector = None
        self._transcript_cache = None
        self.last_details = {}

    def _frames(self, media, track, origin):
        import torch
        from emotion_assistant.file_tracks import video_frames
        from emotion_assistant.paths import RUNTIME
        from scripts.chsims_teacher_data import _subtitle_detector, model_frame, redact_subtitles

        if self._detector is None:
            self._detector, _ = _subtitle_detector(RUNTIME / "chsims-teacher", "cpu", torch)
        frames = []
        for frame, _, _, _ in video_frames(media, track, origin, lambda: None, {}, MAX_FRAMES, FRAME_PERIOD):
            if frame is not None:
                clean, _ = redact_subtitles(frame, self._detector)
                frames.append(model_frame(clean))
        return frames

    def _transcribe(self, media, track, origin):
        from emotion_assistant.clip_inputs import clip_inputs
        from emotion_assistant.file_tracks import audio_windows, read_speech
        from emotion_assistant.models import ModelHub
        from emotion_assistant.paths import MODELS

        stat = media.stat()
        key = (media, stat.st_size, stat.st_mtime_ns)
        if self._transcript_cache is not None and self._transcript_cache[0] == key:
            return self._transcript_cache[1]
        rows = []
        for samples, start, end, _ in read_speech(
            media, track, origin, MODELS, lambda: None, audio_windows(track, origin),
        ):
            if self._asr is None:
                self._asr = ModelHub(MODELS)
                state = self._asr.load_asr()["asr"]
                if not state["ready"]:
                    self._asr = None
                    raise RuntimeError(f"WeMM comparison ASR unavailable: {state['reason']}")
            row = self._asr.transcribe_audio(samples, "wemm-review", start, end, asr_allowed=True)
            if row["reason"].startswith(("inference_error", "model_unavailable")):
                raise RuntimeError(f"WeMM comparison ASR failed: {row['reason']}")
            rows.append(row)
        text = clip_inputs({"transcripts": rows})["text"]
        self._transcript_cache = key, text
        return text

    def predict(self, media: Path, condition: str, transcript: str):
        """Read the original media under the experiment's fixed modality mask."""
        from emotion_assistant.file_tracks import media_info
        from scripts.chsims_teacher_data import waveform_from_track

        allowed = CONDITION_EVIDENCE[condition]
        tracks, origin = media_info(media, want_video="video" in allowed)
        if any(track.duration is not None and track.duration > MAX_SECONDS for track in tracks.values()):
            raise ValueError(f"Clip exceeds the benchmark's {MAX_SECONDS} second limit: {media}")

        evidence = {}
        if "video" in allowed and "video" in tracks:
            frames = self._frames(media, tracks["video"], origin)
            if frames:
                evidence["video"] = frames
        if "audio" in allowed and "audio" in tracks:
            pcm = waveform_from_track(media, tracks["audio"], origin)
            if len(pcm):
                evidence["audio"] = pcm
        if "text" in allowed:
            text = transcript.strip()
            if not text and "audio" in evidence:
                text = self._transcribe(media, tracks["audio"], origin)
            if text:
                evidence["text"] = text
        return self._score(evidence)

    def predict_evidence(self, path, condition):
        """Accept the existing desktop Light-MER worker's bounded evidence file."""
        allowed = CONDITION_EVIDENCE[condition]
        return self._score({key: value for key, value in load_evidence(Path(path)).items() if key in allowed})

    def _score(self, evidence, *, prompt_order=None):
        import torch

        if not evidence:
            self.last_details = {"seen": [], "options_mass": 0.0}
            return dict.fromkeys(CHOICES[:-1], 0.0) | {"abstain": 1.0}
        inputs = self.processor.apply_chat_template(
            _messages(evidence, 1 / FRAME_PERIOD, self.prompt_order if prompt_order is None else prompt_order),
            tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=False,
        )
        if ("pixel_values_videos" in inputs) != ("video" in evidence) or (
            ("audio_feature" in inputs) != ("audio" in evidence)
        ):
            raise ValueError("WeMM encoded a different modality mask from the requested evidence")
        tensors = {
            key: value.to(self.device, dtype=self.dtype) if value.is_floating_point() else value.to(self.device)
            for key, value in inputs.items()
        }
        with torch.inference_mode():
            logits = self.model(**tensors, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            selected = logits[self.choice_ids]
            scores = selected.softmax(dim=-1).cpu().tolist()
            options_mass = (selected.logsumexp(dim=-1) - logits.logsumexp(dim=-1)).exp().item()
        if not np.isfinite(scores).all() or not np.isfinite(options_mass):
            raise ValueError("WeMM returned nonfinite option scores")
        self.last_details = {"seen": sorted(evidence), "options_mass": options_mass}
        return dict(zip(CHOICES, scores, strict=True))
