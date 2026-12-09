from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from scripts import chsims_teacher_data
from scripts.wemm_reviewer import ORIGINAL_PROMPT, POSITIVE_FIRST_PROMPT, WemmReviewer, _messages


@pytest.mark.parametrize(
    ("condition", "expected", "can_transcribe"),
    [
        ("complete", {"video", "audio", "text"}, True),
        ("no_visual", {"audio", "text"}, True),
        ("no_audio", {"video", "text"}, False),
        ("no_text", {"video", "audio"}, False),
    ],
)
def test_original_media_masks_are_applied_before_decoding(monkeypatch, tmp_path, condition, expected, can_transcribe):
    from emotion_assistant import file_tracks

    calls = set()
    track = SimpleNamespace(duration=1.0)
    monkeypatch.setattr(file_tracks, "media_info", lambda media, want_video: (
        {"audio": track, **({"video": track} if want_video else {})}, 0.0,
    ))

    def frames(*_):
        calls.add("video")
        return [np.zeros((8, 8, 3), np.uint8)]

    def waveform(*_):
        calls.add("audio")
        return np.ones(8000, np.float32)

    def transcribe(*_):
        calls.add("asr")
        return "本地转写"

    renderer = object.__new__(WemmReviewer)
    monkeypatch.setattr(renderer, "_frames", frames)
    monkeypatch.setattr(renderer, "_transcribe", transcribe)
    monkeypatch.setattr(renderer, "_score", lambda evidence: set(evidence))
    monkeypatch.setattr(chsims_teacher_data, "waveform_from_track", waveform)
    transcript = "" if can_transcribe else "裁剪前存在的字幕"
    assert renderer.predict(tmp_path / "clip.mp4", condition, transcript) == expected
    assert calls == (expected - {"text"}) | ({"asr"} if can_transcribe else set())


def test_packed_video_contains_only_masked_frames_and_no_embedded_audio():
    video = np.zeros((2, 8, 8, 3), np.uint8)
    parts = _messages({"text": "台词", "video": video}, 2.0)[-1]["content"]
    visual = parts[0]
    assert visual["type"] == "video" and "audio" not in visual
    with ZipFile(BytesIO(visual["video"])) as archive:
        assert archive.namelist() == ["000.png", "001.png"]
    assert "台词文字：『台词』" in parts[-1]["text"]


def test_existing_evidence_npz_conforms_to_requested_mask(monkeypatch, tmp_path):
    path = tmp_path / "worker.npz"
    np.savez(path, transcript="仅音画时必须清除", frames=np.zeros((2, 224, 224, 3), np.uint8),
             audio=np.ones(8000, np.float32))
    renderer = object.__new__(WemmReviewer)
    monkeypatch.setattr(renderer, "_score", lambda evidence: set(evidence))
    assert renderer.predict_evidence(path, "no_text") == {"video", "audio"}
    assert renderer.predict_evidence(path, "no_audio") == {"video", "text"}


def test_positive_first_reorders_sections_without_relabeling_or_changing_transcript():
    evidence = {"text": "A 负向：是字幕里说的话。"}
    original = _messages(evidence, 2.0, ORIGINAL_PROMPT)[-1]["content"][-1]["text"]
    reordered = _messages(evidence, 2.0, POSITIVE_FIRST_PROMPT)[-1]["content"][-1]["text"]
    a, b, c, d = (original.index(s) for s in ("A 负向：", "B 中性：", "C 正向：", "D 证据不足："))
    assert reordered == original[:a] + original[c:d] + original[b:c] + original[a:b] + original[d:]
