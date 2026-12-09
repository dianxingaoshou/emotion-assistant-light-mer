"""Estimate available evidence quality from the existing media preparation."""

import math

import numpy as np


MODALITIES = ("audio", "visual", "text")
QUALITY_PROFILES = {
    "soft_conservative": {"audio": .12, "visual": .12, "text": .04},
    "soft_moderate": {"audio": .28, "visual": .25, "text": .08},
    "soft_av": {"audio": .30, "visual": .45, "text": 0.0},
    "soft_visual": {"audio": .10, "visual": .40, "text": 0.0},
}


def validated_strengths(profile):
    strengths = profile.get("strengths")
    if profile.get("mode") != "quality_soft_gate" or not isinstance(strengths, dict) or set(strengths) != set(MODALITIES):
        raise ValueError("Invalid Light-MER quality profile")
    if not all(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= .45
               for value in strengths.values()):
        raise ValueError("Light-MER quality strengths must be finite and within [0, 0.45]")
    return strengths


def _audio_quality(pcm):
    waveform = np.asarray(pcm, dtype=np.float32)
    usable = waveform.size // 320 * 320
    frames = waveform[:usable].reshape(-1, 320) if usable else waveform.reshape(1, -1)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    reference = float(np.quantile(rms, .9))
    activity = float(np.mean(rms >= max(.004, min(.015, .18 * reference))))
    clipped = float(np.mean(np.abs(waveform) >= .98))
    quality = min(1.0, activity / .45) * (1.0 - min(.7, clipped * 5.0))
    return quality, activity, clipped


def review_audio_signals(path):
    """Use only the same bounded waveform handed to the local reviewer."""
    with np.load(path, allow_pickle=False) as evidence:
        if "audio" not in evidence:
            return {}
        pcm = evidence["audio"]
        if not pcm.size:
            return {}
    _, activity, clipped = _audio_quality(pcm)
    return {"audio_activity_fraction": activity, "audio_clipped_fraction": clipped}


def evidence_weights(evidence, meta, pcm, transcript_source, profile):
    """Return attenuation factors and compact diagnostics for observed streams."""
    strengths = validated_strengths(profile)
    available = set(evidence)
    quality, signals = {}, {}
    if "visual" in available:
        decoded = meta.get("decoded_frames", 0)
        detected = meta.get("face_frames", 0)
        coverage = min(1.0, max(0.0, detected / decoded)) if decoded else 0.0
        quality["visual"] = min(1.0, coverage / .75)
        signals["face_frame_fraction"] = coverage
    if "audio" in available:
        value, activity, clipped = _audio_quality(pcm) if pcm is not None and np.size(pcm) else (.75, None, None)
        quality["audio"] = value
        signals.update(audio_activity_fraction=activity, audio_clipped_fraction=clipped)
    if "text" in available:
        signals["transcript_source"] = transcript_source
        if transcript_source in ("reference", "provided"):
            quality["text"] = 1.0
        elif transcript_source == "local_sensevoice":
            quality["text"] = .60 + .35 * quality.get("audio", .75)
        else:
            quality["text"] = .80

    weights = {key: 1.0 - strengths[key] * (1.0 - value) for key, value in quality.items()}
    if len(weights) <= 1:
        weights = dict.fromkeys(weights, 1.0)
    return weights, {**signals, "modality_quality": quality}
