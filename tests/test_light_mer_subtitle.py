from threading import Barrier

import numpy as np

from scripts import light_mer_adapter as adapter
from scripts.chsims_teacher_data import redact_subtitles
from scripts.light_mer_subtitle import parallel_redaction, temporal_redaction


def test_parallel_full_ocr_keeps_order_and_isolates_detector_state():
    class Detector:
        def __init__(self, barrier):
            self.barrier = barrier
            self.current = None

        def __call__(self, frame):
            marker = int(frame[0, 0, 0])
            self.current = marker
            if self.barrier:
                self.barrier.wait(timeout=5)
            assert self.current == marker
            box = np.array([[[marker, 10], [marker + 8, 10], [marker + 8, 15], [marker, 15]]], dtype=np.float32)
            return box, 0

    frames = [np.full((48, 64, 3), marker, dtype=np.uint8) for marker in (11, 33)]
    expected = [redact_subtitles(frame, Detector(None)) for frame in frames]
    concurrent = Detector(Barrier(2))
    actual = parallel_redaction(frames, concurrent)
    assert concurrent.current is None
    for (image, boxes), (known, known_boxes) in zip(actual, expected, strict=True):
        assert boxes == known_boxes == 1
        assert np.array_equal(image, known)
        assert not np.any(image[round(48 * .72):])


def test_temporal_redaction_reads_new_upper_overlay():
    anchor = np.full((48, 64, 3), 200, dtype=np.uint8)
    changed = anchor.copy()
    changed[4:14, 24:44] = 50
    detector_calls = []

    def read(frame):
        detector_calls.append(frame)
        boxes = np.array([[[24, 4], [44, 4], [44, 14], [24, 14]]], dtype=np.float32)
        return (boxes if frame[5, 25, 0] == 50 else None), 0

    masked, calls, reused = temporal_redaction([anchor, anchor.copy(), changed], read)
    assert calls == 2 and reused == 1
    assert detector_calls[1] is changed
    assert masked[2][1] == 1 and not np.any(masked[2][0][4:14, 24:44])


def test_temporal_mode_uses_original_masking_for_missing_text(monkeypatch, tmp_path):
    frames = [np.full((48, 64, 3), 200, dtype=np.uint8)] * 3

    class Faces:
        def __init__(self):
            self.calls = 0

        def ocr(self, _frame):
            self.calls += 1
            return None, 0

        redact = staticmethod(redact_subtitles)

        def crop(self, frame):
            assert not np.any(frame[round(48 * .72):])
            return None

    model = object.__new__(adapter.LightMER)
    model.subtitle_mode = "temporal"
    model._faces = Faces()
    monkeypatch.setattr(adapter, "_read_frames", lambda _file: frames)
    output = model.predict(tmp_path / "sample.mp4", "no_text", "withheld", decoded_audio=None)
    assert model._faces.calls == 3
    assert output["evidence"] == []
    assert output["media_preparation"]["subtitle_redaction"] == "full"
