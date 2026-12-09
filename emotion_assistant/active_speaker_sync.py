"""Frame-level active-speaker scores from the authors' LR-ASD AVA checkpoint."""

import hashlib
import importlib
import sys
from pathlib import Path
from threading import Lock
from types import ModuleType

import numpy as np


MODEL_COMMIT = "1b6dcd2d8fc2895683de6508ec6294ec47d388ca"
CHECKPOINT_SHA256 = "85e6c77fc981595234790d1e128ebb60352d37726b2445e0ef8891e2512fe9e3"
SOURCE_HASHES = {
    "model/Model.py": "7c2225fd03b4de081d2b01463d626371b4c344d72d990daaa47f9e5a2abe6682",
    "model/Encoder.py": "5018cc65810a9e584e3a44a905818c36fb95f654bdba677e7cbd718e5b0fe821",
    "model/Classifier.py": "0b09bfdbb3b9f1131acde59707e56335d51b4547a778e74dc17689eda2bf8848",
    "weight/pretrain_AVA.model": CHECKPOINT_SHA256,
}
VIDEO_FPS = 25
AUDIO_SAMPLE_RATE = 16_000
FACE_SIDE = 112
_FEATURES_PER_FRAME = 4
_MODEL_CONTEXT_FRAMES = 6 * VIDEO_FPS
_IMPORT_LOCK = Lock()


def _verify_checkout(source):
    for name, expected in SOURCE_HASHES.items():
        path = source / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected content for pinned LR-ASD file: {path}")


def _upstream_model(source):
    # The author's model uses absolute imports from a generic "model" namespace.
    # Resolve only the verified modules during construction, then restore it.
    names = ("model", "model.Model", "model.Encoder", "model.Classifier")
    with _IMPORT_LOCK:
        previous = {name: sys.modules.pop(name, None) for name in names}
        package = ModuleType("model")
        package.__path__ = [str(source / "model")]
        sys.modules["model"] = package
        try:
            return importlib.import_module("model.Model").ASD_Model()
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module


def prepare_face(frame_bgr, xyxy):
    """Crop a visible face with the author's asymmetric, mouth-centered geometry."""
    import cv2

    height, width = frame_bgr.shape[:2]
    left, top, right, bottom = map(float, xyxy)
    if not (np.isfinite((left, top, right, bottom)).all() and left < right and top < bottom):
        return None
    visible_width = min(right, width) - max(left, 0)
    visible_height = min(bottom, height) - max(top, 0)
    if visible_width < (right - left) / 2 or visible_height < (bottom - top) / 2:
        return None

    half_size = max(right - left, bottom - top) / 2
    cx, cy = (left + right) / 2, (top + bottom) / 2
    scale = 0.40
    x1, x2 = int(np.floor(cx - half_size * (1 + scale))), int(np.floor(cx + half_size * (1 + scale)))
    y1, y2 = int(np.floor(cy - half_size)), int(np.floor(cy + half_size * (1 + 2 * scale)))
    context = frame_bgr[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if not context.size:
        return None
    context = cv2.copyMakeBorder(
        context, max(-y1, 0), max(y2 - height, 0), max(-x1, 0), max(x2 - width, 0),
        cv2.BORDER_CONSTANT, value=(110, 110, 110),
    )
    face = cv2.resize(cv2.cvtColor(context, cv2.COLOR_BGR2GRAY), (224, 224))
    return face[56:168, 56:168].copy()


class ActiveSpeakerSync:
    """Score a contiguous 25-fps face track aligned to 16 kHz mono PCM."""

    def __init__(self, source, device):
        import torch
        from python_speech_features import mfcc

        source = Path(source).resolve()
        _verify_checkout(source)
        checkpoint = torch.load(source / "weight/pretrain_AVA.model", map_location="cpu", weights_only=True)
        self._mfcc = mfcc
        self._torch = torch
        self._device = torch.device(device)
        self._model = _upstream_model(source)
        self._head = torch.nn.Linear(128, 2)
        self._model.load_state_dict(
            {key[len("model."):]: value for key, value in checkpoint.items() if key.startswith("model.")},
            strict=True,
        )
        self._head.load_state_dict(
            {key[len("lossAV.FC."):]: value for key, value in checkpoint.items() if key.startswith("lossAV.FC.")},
            strict=True,
        )
        self._model.to(self._device).eval()
        self._head.to(self._device).eval()

    def score_track(self, audio_16k, face_array_uint8):
        """Return speaking posteriors for overlapping frames, starting at track start."""
        audio = np.asarray(audio_16k)
        faces = np.asarray(face_array_uint8)
        if audio.ndim != 1 or audio.dtype.kind != "f" or not np.isfinite(audio).all():
            raise ValueError("LR-ASD requires finite, mono, floating-point PCM at 16 kHz")
        if faces.ndim != 3 or faces.shape[1:] != (FACE_SIDE, FACE_SIDE) or faces.dtype != np.uint8:
            raise ValueError("LR-ASD requires uint8 grayscale faces shaped (T, 112, 112)")

        # The official MFCC is computed from signed 16-bit WAV. Its energy feature
        # depends on amplitude, so normalizing it to [-1, 1] would shift the scores.
        audio = audio[: len(faces) * (AUDIO_SAMPLE_RATE // VIDEO_FPS)]
        if not len(audio):
            return np.empty(0, dtype=np.float32)
        pcm = np.clip(audio * 32768.0, -32768, 32767).astype(np.int16)
        features = self._mfcc(pcm, AUDIO_SAMPLE_RATE, numcep=13, winlen=.025, winstep=.010)
        frames = min(len(faces), len(features) // _FEATURES_PER_FRAME)
        if not frames:
            return np.empty(0, dtype=np.float32)

        torch = self._torch
        probabilities = []
        with torch.inference_mode():
            for start in range(0, frames, _MODEL_CONTEXT_FRAMES):
                end = min(start + _MODEL_CONTEXT_FRAMES, frames)
                mfcc = features[start * _FEATURES_PER_FRAME:end * _FEATURES_PER_FRAME]
                acoustics = torch.as_tensor(mfcc, dtype=torch.float32, device=self._device).unsqueeze(0)
                images = torch.as_tensor(faces[start:end], dtype=torch.float32, device=self._device).unsqueeze(0)
                audio_embedding = self._model.forward_audio_frontend(acoustics)
                visual_embedding = self._model.forward_visual_frontend(images)
                joint = self._model.forward_audio_visual_backend(audio_embedding, visual_embedding)
                probabilities.append(self._head(joint).softmax(dim=-1)[:, 1].cpu().numpy())
        scores = np.concatenate(probabilities)
        if len(scores) != frames or not np.isfinite(scores).all():
            raise ValueError("LR-ASD returned malformed active-speaker scores")
        return scores
