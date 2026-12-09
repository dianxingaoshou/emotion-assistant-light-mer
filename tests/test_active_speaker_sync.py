import numpy as np
import pytest

from emotion_assistant.active_speaker_sync import ActiveSpeakerSync, prepare_face


def test_face_preprocessing_returns_contiguous_grayscale_for_edge_face():
    pytest.importorskip("cv2")
    image = np.full((125, 200, 3), 200, dtype=np.uint8)
    face = prepare_face(image, (170, 85, 203, 125))

    assert face.shape == (112, 112)
    assert face.dtype == np.uint8
    assert face.flags.c_contiguous
    assert 110 <= face.min() < face.max() <= 200
    assert prepare_face(image, (195, 90, 225, 125)) is None


def test_active_speaker_inference_rejects_shape_mismatches():
    scorer = ActiveSpeakerSync.__new__(ActiveSpeakerSync)
    faces = np.zeros((1, 112, 112), dtype=np.uint8)
    audio = np.ones(640, dtype=np.float32)

    with pytest.raises(ValueError, match="mono"):
        scorer.score_track(audio.reshape(1, -1), faces)
    with pytest.raises(ValueError, match="grayscale"):
        scorer.score_track(audio, faces[..., None])


def test_active_speaker_has_no_scores_without_overlapping_audio_or_video():
    scorer = ActiveSpeakerSync.__new__(ActiveSpeakerSync)
    audio = np.ones(640, dtype=np.float32)
    faces = np.zeros((1, 112, 112), dtype=np.uint8)

    assert scorer.score_track(audio, faces[:0]).shape == (0,)
    assert scorer.score_track(audio[:0], faces).shape == (0,)
