"""Resident core of the old ordered teacher for paired Light-MER benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts.benchmark_chsims_teacher import prepared
from scripts.chsims_teacher_data import LABELS, VIEWS, evidence_for, make_preparer
from scripts.desktop_teacher_runtime import _blocks, _records, configure, frozen_path


MODEL = "legacy-omni-frozen-fusion"
CONDITIONS = ("complete", "no_visual", "no_audio", "no_text")
FUSION_POLICY = "missing-evidence/fusion-heads.json"


def _review_scores(values, labels=LABELS):
    scores = np.asarray(values, dtype=float)
    if (scores.shape != (len(labels),) or not np.isfinite(scores).all()
            or (scores < 0).any() or not np.isclose(scores.sum(), 1.0, atol=1e-6)):
        return None
    return dict(zip(labels, scores.tolist(), strict=True))


class LegacyTeacher:
    """Reuse the pinned Omni-3B encoder and original whole-missing fusion heads."""

    def __init__(self, runtime, models=None, *, use_semantic_embeddings=True):
        self.runtime = Path(runtime).resolve()
        model_dir = Path(configure(self.runtime)).resolve()
        self.models = Path(models).resolve() if models is not None else model_dir
        if self.models != model_dir:
            raise ValueError("Legacy preparation uses the configured project model directory")
        from scripts import chsims_teacher_robustness

        self.robust = chsims_teacher_robustness
        self.use_semantic_embeddings = use_semantic_embeddings
        path = frozen_path(self.runtime / "full", FUSION_POLICY)
        self.fusion = json.loads(path.read_text(encoding="utf-8"))
        self.tmp = self.runtime.parent / "tmp"
        self.tmp.mkdir(exist_ok=True)
        self.omni = None
        self.face_hub = None
        self._preparers = {}
        self._cache_owner = object()

    def warm_model(self):
        """Load the verified resident model and return newly spent seconds."""
        if self.omni is not None:
            return 0.0
        from scripts.chsims_omni_teacher import OmniTeacher

        started = perf_counter()
        self.omni = OmniTeacher(self.runtime / "omni-3b")
        return perf_counter() - started

    def _cache_for(self, media, cache):
        if cache is None:
            return {}
        if not isinstance(cache, dict):
            raise TypeError("Legacy extraction cache must be a dictionary")
        stat = media.stat()
        identity = (self._cache_owner, media, stat.st_size, stat.st_mtime_ns)
        if cache.get("identity") != identity:
            cache.clear()
            cache["identity"] = identity
        return cache

    def _prepare_media(self, media, *, visual, transcribe, cache, stages):
        from emotion_assistant.file_tracks import media_info

        if "tracks" not in cache:
            cache["tracks"] = media_info(media, want_video=True)
        media_tracks = cache["tracks"]
        include_visual = visual and "video" in media_tracks[0]
        if "audio" not in media_tracks[0]:
            transcribe = False
        mode = (transcribe, include_visual)
        prepared_modes = cache.setdefault("prepared", {})
        for (has_asr, has_visual), contents in prepared_modes.items():
            if (not transcribe or has_asr) and (not include_visual or has_visual):
                return contents

        if mode not in self._preparers:
            started = perf_counter()
            self._preparers[mode] = make_preparer(self.runtime, device="cuda", transcribe=transcribe,
                                                  include_visual=include_visual)
            stages["preparation_load"] = perf_counter() - started
        with TemporaryDirectory(prefix="legacy-teacher-", dir=self.tmp) as folder:
            scratch = Path(folder)
            destination = scratch / "media" / "clip.npz"
            destination.parent.mkdir()
            self._preparers[mode](media, destination, media_tracks=media_tracks)
            contents = prepared(scratch, "clip")
        prepared_modes[mode] = contents
        return contents

    def _masked_media(self, original, pcm, frames, speech, condition, transcript):
        mask = self.robust.WHOLE[condition]
        selected = {"video" if key == "visual" else key for key, bit in self.robust.CHANNEL.items() if bit & mask}
        info = dict(original)
        if "text" not in selected or ("audio" not in selected and transcript is None):
            info["text"] = ""
        elif transcript is not None:
            info["text"] = transcript.strip()
        if "audio" not in selected:
            info["audio"], pcm, speech = None, pcm[:0], speech[:0]
        if "video" not in selected:
            info["visual"], frames = None, frames[:0]
        return selected, info, pcm, frames, speech

    def _representation(self, evidence, cache, stages):
        from emotion_assistant.models import ModelHub
        from scripts.chsims_face_teacher import face_crops

        stages["omni_load"] = self.warm_model() if evidence else 0.0
        native, face = {}, {}
        vectors = cache.setdefault("representations", {})
        for view, modality in (("text", "text"), ("audio", "audio"), ("visual", "video")):
            if modality not in evidence:
                continue
            key = (view, evidence[modality] if modality == "text" else None)
            if key not in vectors:
                _, result = self.omni.score(view, [{modality: evidence[modality]}], capture=True)
                vectors[key] = result[0]
            native.update({f"{view}_{field}": value for field, value in vectors[key].items()})
        if "video" in evidence:
            if "face" not in vectors:
                if self.face_hub is None:
                    self.face_hub = ModelHub(self.models, enable_asr=False)
                    status = self.face_hub.load_visual()
                    if not all(item["ready"] for item in status.values()):
                        raise RuntimeError(f"Frozen face extraction unavailable: {status}")
                crops, _ = face_crops(evidence["video"], self.face_hub.analyze_frame)
                new_face = {}
                if len(crops):
                    _, result = self.omni.score("visual", [{"video": crops}], capture=True)
                    new_face = {key: result[0][key] for key in ("context", "frames")}
                vectors["face"] = new_face
            face = vectors["face"]
        return native, face

    def _review_projections(self, blocks, predictions):
        views = {}
        if (desktop := _review_scores(predictions["desktop"][0])) is not None:
            views["desktop"] = desktop
        for view in ("text", "visual"):
            mask = self.robust.CHANNEL[view]
            response, actual = self.robust.robust_predict(blocks, mask, self.fusion)
            if int(actual[0]) == mask and (scores := _review_scores(response["teacher"][0])) is not None:
                views[view] = scores
        return views

    def _review_joint(self, evidence, question):
        result = self.omni.score("full", [evidence], question_builder=question)[0]
        choices = (*LABELS, "abstain")
        scores = result["scores"]
        if set(scores) != set(choices) or set(result["seen"]) != {"text", "video"}:
            raise ValueError("Qwen review inputs or label options differed from the requested view")
        scores = _review_scores([scores[name] for name in choices], choices)
        mass = result["options_mass"]
        if (scores is None or not np.isfinite(mass) or not 0 <= mass <= 1
                or result["label"] != max(scores, key=scores.__getitem__)):
            raise ValueError("Qwen review returned invalid scores")
        return {"label": result["label"], "scores": scores, "options_mass": float(mass),
                "seen": list(result["seen"])}

    def predict_media(self, media, condition, transcript=None, cache=None, *, review_views=False,
                      review_question=None):
        """Score only the evidence available under the requested input mask."""
        if condition not in CONDITIONS:
            raise ValueError(f"Invalid legacy teacher condition: {condition}")
        if transcript is not None and not isinstance(transcript, str):
            raise TypeError("Supply text as a string or None for automatic transcription")
        started = perf_counter()
        media = Path(media).resolve()
        stages = {}

        def finish(status, **fields):
            result = {"model": MODEL, "status": status, "label": None, "scores": None,
                      "requested_condition": condition, "used_modalities": [], "evidence": [],
                      "timing": {"total_s": perf_counter() - started, "stages_s": stages}}
            return {**result, **fields}

        try:
            return self._predict_media(media, condition, transcript, self._cache_for(media, cache), stages, finish,
                                       review_views=review_views, review_question=review_question)
        except (ImportError, OSError, ValueError, RuntimeError, KeyError) as exc:
            return finish("error", error_type=type(exc).__name__, error=str(exc)[:320])

    def _predict_media(self, media, condition, transcript, cache, stages, finish, *, review_views=False,
                       review_question=None):
        from emotion_assistant.chinese_affect import HAN
        from emotion_assistant.foundation_embeddings import embed_texts
        from threadpoolctl import threadpool_limits

        stage = perf_counter()
        transcribe = transcript is None and condition in ("complete", "no_visual")
        prepared_media = self._prepare_media(media, visual=condition != "no_visual",
                                             transcribe=transcribe, cache=cache, stages=stages)
        selected, info, pcm, video, speech = self._masked_media(*prepared_media, condition, transcript)
        evidence = evidence_for("full", info["text"], pcm, video)
        stages["media_preparation"] = perf_counter() - stage - stages.get("preparation_load", 0.0)

        stage = perf_counter()
        native, face = self._representation(evidence, cache, stages)
        embedding = None
        if self.use_semantic_embeddings and HAN.search(info["text"]):
            text_cache = cache.setdefault("text_embeddings", {})
            text = info["text"]
            if text not in text_cache:
                text_cache[text] = embed_texts([text])[0]
            embedding = text_cache[text]
        stages["representations"] = perf_counter() - stage - stages.get("omni_load", 0.0)

        stage = perf_counter()
        with threadpool_limits(limits=4, user_api="blas"):
            baseline = dict(_records(info, speech, selected, VIEWS, embedding))
            blocks = _blocks(self.fusion, info, speech, native, face, baseline)
            predictions, actual = self.robust.robust_predict(blocks, self.robust.WHOLE[condition], self.fusion)
        stages["fusion"] = perf_counter() - stage
        scores = predictions["teacher"][0]
        modalities = [name for name, bit in self.robust.CHANNEL.items() if int(actual[0]) & bit]
        observed = next(name for name, bits in self.robust.WHOLE.items() if bits == int(actual[0]))
        fields = {"condition": observed, "used_modalities": modalities, "evidence": modalities,
                  "duration_s": info["duration_s"], "text_embedding_used": embedding is not None}
        if not np.isfinite(scores).all():
            return finish("insufficient_evidence", **fields)
        if (scores < 0).any() or not np.isclose(scores.sum(), 1.0, atol=1e-6):
            raise ValueError("Invalid legacy teacher probability distribution")
        if review_views and condition == "no_audio" and observed == "no_audio" and set(evidence) == {"text", "video"}:
            review = {}
            status = {}
            started = perf_counter()
            try:
                with threadpool_limits(limits=4, user_api="blas"):
                    review.update(self._review_projections(blocks, predictions))
                status["projections"] = "ok" if {"text", "visual", "desktop"} <= review.keys() else "partial"
            except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError):
                status["projections"] = "unavailable"
            stages["review_projections"] = perf_counter() - started
            if callable(review_question):
                started = perf_counter()
                try:
                    review["joint"] = self._review_joint(evidence, review_question)
                    status["joint"] = "ok"
                except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError):
                    status["joint"] = "unavailable"
                stages["review_joint"] = perf_counter() - started
            fields.update(review_views=review, review_status=status)
        return finish("ok", label=LABELS[int(scores.argmax())],
                      scores=dict(zip(LABELS, scores.tolist(), strict=True)), **fields)
