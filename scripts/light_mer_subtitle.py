"""Alternative subtitle masking schedules for sampled video frames."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np

from scripts.chsims_teacher_data import redact_subtitles


MODES = ("full", "temporal", "parallel")
MAX_REUSES_PER_KEYFRAME = 2


def _same_content(frame, anchor, visible):
    if frame.shape != anchor.shape or not visible.size:
        return False
    import cv2

    height = visible.shape[0]
    diff = cv2.absdiff(frame[:height], anchor[:height])
    diff[~visible] = 0
    # Compare the entire unmasked image, including overlays outside the caption
    # band. A small localized change conservatively triggers a fresh OCR pass.
    high = np.any(diff > 18, axis=2).astype(np.uint8)
    if np.count_nonzero(high) > 0.002 * visible.size:
        return False
    local_peak = cv2.boxFilter(high.astype(np.float32), -1, (16, 16), normalize=False)
    return bool(local_peak.max(initial=0) < 12 and diff.mean() < 1.5)


def temporal_redaction(frames, detector):
    """Yield the existing padded OCR mask per frame and count real detections."""
    masked = []
    anchor, visible, boxes = None, None, None
    calls = reused = since_key = 0
    for frame in frames:
        if (anchor is not None and since_key < MAX_REUSES_PER_KEYFRAME
                and _same_content(frame, anchor, visible)):
            reused += 1
            since_key += 1
        else:
            boxes, _ = detector(frame)
            anchor = frame
            calls += 1
            since_key = 0
            # Obtain exactly the same visible area as the existing redactor,
            # with its original coordinate padding and fixed bottom mask.
            height = round(frame.shape[0] * .72)
            if height:
                marker = np.ones(frame.shape[:2], dtype=np.uint8)
                marker, _ = redact_subtitles(marker, lambda _frame: (boxes, None))
                visible = marker[:height].astype(bool)
            else:
                visible = np.zeros(frame.shape[:2], dtype=bool)
        masked.append(redact_subtitles(frame, lambda _frame: (boxes, None)))
    return masked, calls, reused


def parallel_redaction(frames, detector, *, workers=2):
    """Run full OCR on every frame with an isolated preprocessing binding."""
    if len(frames) < 2 or workers == 1:
        return [redact_subtitles(frame, detector) for frame in frames]

    def mask(frame):
        # The RapidOCR detector reassigns its own preprocessing object on every
        # call. Shallow copies isolate that field while sharing the ONNX session.
        return redact_subtitles(frame, copy(detector))

    with ThreadPoolExecutor(max_workers=min(workers, len(frames))) as executor:
        return list(executor.map(mask, frames))
