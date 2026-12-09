import json
import sys
from time import monotonic

import numpy as np
import pytest

from emotion_assistant.omni_reviewer import OmniReviewer
from scripts.light_mer_omni_worker import MAX_AUDIO_SAMPLES, MAX_FRAMES, MAX_TRANSCRIPT_CHARS, load_evidence


@pytest.fixture
def fake_worker(tmp_path):
    script = tmp_path / "reviewer.py"
    script.write_text(
        """import json
import sys
import time

print(json.dumps(dict(kind="ready")), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    evidence = request["evidence"]
    if evidence == "delay":
        time.sleep(2)
    abstain = evidence == "abstain"
    reply = dict(id=request["id"], status="abstain" if abstain else "ok",
                 label=None if abstain else "neutral", seen=["text"], options_mass=0.5,
                 scores=dict(negative=0.1, neutral=0.1 if abstain else 0.6,
                             positive=0.1, abstain=0.7 if abstain else 0.2))
    if evidence == "bad_id":
        reply["id"] = "different request"
    print(json.dumps(reply), flush=True)
""", encoding="utf-8"
    )
    return [sys.executable, "-u", str(script)]


def test_resident_worker_reuses_process_and_handles_abstain(fake_worker):
    with OmniReviewer(fake_worker) as reviewer:
        assert reviewer.wait_ready(deadline=monotonic() + 5)
        original = reviewer._process.pid
        regular = reviewer.review("prepared evidence", deadline=monotonic() + 2)
        assert regular["status"] == "ok" and regular["label"] == "neutral"
        assert regular["seen"] == ["text"]
        abstained = reviewer.review("abstain", deadline=monotonic() + 2)
        assert abstained["status"] == "abstain" and abstained["label"] is None
        assert reviewer._process.pid == original


def test_hung_worker_cannot_hold_the_caller_past_deadline(fake_worker):
    with OmniReviewer(fake_worker) as reviewer:
        assert reviewer.wait_ready(deadline=monotonic() + 5)
        original = reviewer._process
        started = monotonic()
        timed_out = reviewer.review("delay", deadline=started + 0.1)
        assert timed_out["status"] == "timeout" and timed_out["label"] is None
        assert monotonic() - started < 0.5
        assert not reviewer.ready
        original.wait(timeout=1)
        assert reviewer.wait_ready(deadline=monotonic() + 5)
        resumed = reviewer.review("prepared evidence", deadline=monotonic() + 2)
        assert resumed["status"] == "ok"


def test_cancellation_discards_review_and_bad_protocol_is_rejected(fake_worker):
    with OmniReviewer(fake_worker) as reviewer:
        assert reviewer.wait_ready(deadline=monotonic() + 5)
        original = reviewer._process
        stop_at = monotonic() + 0.06
        cancelled = reviewer.review("delay", deadline=monotonic() + 2, cancelled=lambda: monotonic() >= stop_at)
        assert cancelled["status"] == "cancelled" and cancelled["label"] is None
        original.wait(timeout=1)
        assert reviewer.wait_ready(deadline=monotonic() + 5)
        bad_reply = reviewer.review("bad_id", deadline=monotonic() + 2)
        assert bad_reply["status"] == "error" and bad_reply["label"] is None
        assert not reviewer.ready


def test_evidence_loading_caps_payload_and_preserves_missing_modalities(tmp_path):
    one = tmp_path / "only_audio.npz"
    np.savez(one, audio=np.arange(MAX_AUDIO_SAMPLES * 2, dtype=np.float32))
    only_audio = load_evidence(one)
    assert set(only_audio) == {"audio"}
    assert only_audio["audio"].size == MAX_AUDIO_SAMPLES
    assert only_audio["audio"][0] == MAX_AUDIO_SAMPLES // 2

    more = tmp_path / "text_video.npz"
    frames = np.arange(9, dtype=np.uint8)[:, None, None, None] + np.zeros((9, 224, 224, 3), dtype=np.uint8)
    np.savez(more, transcript="情" * (MAX_TRANSCRIPT_CHARS + 1), frames=frames)
    visual = load_evidence(more)
    assert set(visual) == {"text", "video"}
    assert visual["video"].shape == (MAX_FRAMES, 224, 224, 3)
    assert visual["video"][0, 0, 0, 0] == 0
    assert visual["video"][-1, 0, 0, 0] == 8
    assert len(visual["text"]) == MAX_TRANSCRIPT_CHARS

    bad = tmp_path / "unknown_member.npz"
    np.savez(bad, other=json.dumps({"video": "unknown"}))
    with pytest.raises(ValueError, match="Invalid reviewer evidence archive"):
        load_evidence(bad)
