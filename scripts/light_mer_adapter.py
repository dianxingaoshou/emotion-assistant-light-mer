"""Native Windows raw-media adapter for the pinned Light-MER Stage 2 model.

The architecture and checkpoint names follow GAIR-Lab/Light-MER at
88fa0eb189dd7acf421df9dc8fcec2203e253114. Only the released attention-based
student is constructed, so training and descriptive-evaluation dependencies
are unnecessary. Classification uses the next-token scores of three labels.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn


LABELS = ("negative", "neutral", "positive")
MISSING = {"complete": None, "no_visual": "visual", "no_audio": "audio", "no_text": "text"}
SOURCE_REVISION = "88fa0eb189dd7acf421df9dc8fcec2203e253114"
PATCH_TOKENS = ("<ImageHere>", "<AudioHere>", "<FrameHere>", "<FaceHere>", "<MultiHere>")
RESPONSE_STEM = "The character's sentiment state is"
CHECKPOINT = "checkpoints/stage2-mgrpo-qwen3-0.6b/checkpoint_005000_grpo.pth"
SAMPLE_RATE = 16_000
N_CLIPS = 8
MAX_SECONDS = 60
UNEVALUATED_AUDIO = object()


@contextmanager
def timed(stages, name):
    started = perf_counter()
    try:
        yield
    finally:
        stages[name] = perf_counter() - started


def bind_prepared_cache(media_path, cache, subtitle_mode):
    """Bind an extraction cache to one unchanged source clip."""
    if cache is None:
        return
    if not isinstance(cache, dict) or subtitle_mode != "parallel":
        raise ValueError("Prepared caching requires a dictionary and parallel subtitle masking")
    path = Path(media_path).resolve()
    stat = path.stat()
    identity = (path, stat.st_size, stat.st_mtime_ns)
    if cache.get("identity") != identity:
        cache.clear()
        cache["identity"] = identity


def _open_media(path):
    import av

    return av.open(str(path), options={"protocol_whitelist": "file"})


def _read_frames(path):
    def sample(source, stream, count):
        # Match the released load_face uniform index convention.
        indices = {index * count // N_CLIPS for index in range(N_CLIPS)}
        frames = []
        for index, frame in enumerate(source.decode(stream)):
            if index not in indices:
                continue
            image = frame.to_ndarray(format="bgr24")
            rotation = getattr(frame, "rotation", 0) or 0
            if rotation in (-180, -90, 90, 180):
                image = np.ascontiguousarray(np.rot90(image, (rotation // 90) % 4))
            frames.append(image)
        return frames, index + 1 if frames else 0

    with _open_media(path) as source:
        stream = next((video for video in source.streams.video
                       if not video.disposition & getattr(type(video.disposition), "attached_pic", 0)), None)
        if stream is None:
            return []
        stream_index = stream.index
        if stream.duration and float(stream.duration * stream.time_base) > MAX_SECONDS:
            raise ValueError(f"Video exceeds the {MAX_SECONDS}-second benchmark clip limit")
        count = stream.frames or sum(1 for _ in source.decode(stream))
        if stream.frames:
            frames, actual_count = sample(source, stream, count)
            if actual_count == count:
                return frames
            count = actual_count
    if not count:
        return []
    with _open_media(path) as source:
        frames, _ = sample(source, source.streams[stream_index], count)
    return frames


def decode_audio(path):
    import av

    with _open_media(path) as source:
        if not source.streams.audio:
            return None
        stream = source.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        waveform = np.zeros(MAX_SECONDS * SAMPLE_RATE, dtype=np.float32)
        origin = float(stream.start_time * stream.time_base) if stream.start_time is not None else None
        end = 0

        def write(frame):
            nonlocal origin, end
            if origin is None:
                origin = frame.time if frame.time is not None else 0.0
            start = round((frame.time - origin) * SAMPLE_RATE) if frame.time is not None else end
            samples = frame.to_ndarray().reshape(-1)
            left, right = max(0, start), start + samples.size
            if right > waveform.size:
                raise ValueError(f"Audio exceeds the {MAX_SECONDS}-second benchmark clip limit")
            if left < right:
                waveform[left:right] = samples[left - start :]
                end = max(end, right)

        for frame in source.decode(stream):
            for converted in resampler.resample(frame):
                write(converted)
        for converted in resampler.resample(None):
            write(converted)
    pcm = waveform[:end]
    return pcm if pcm.size and np.max(np.abs(pcm)) >= 0.002 else None


def _audio_windows(pcm):
    # The released loader pads to two seconds, samples eight equally spaced
    # two-second windows, then centers each while preparing the unused mel path.
    window = 2 * SAMPLE_RATE
    if pcm.size < window:
        pcm = np.pad(pcm, (0, window - pcm.size))
    starts = (index * (pcm.size - window) // (N_CLIPS - 1) for index in range(N_CLIPS))
    result = np.stack([pcm[start : start + window] for start in starts])
    return result - result.mean(axis=1, keepdims=True)


class _FacePreparation:
    def __init__(self, project):
        import cv2
        from scripts.chsims_teacher_data import redact_subtitles

        cv2.setNumThreads(1)
        ocr_packages = project / ".runtime/chsims-teacher/ocr"
        if ocr_packages.is_dir() and str(ocr_packages) not in sys.path:
            sys.path.insert(0, str(ocr_packages))
        from rapidocr_onnxruntime import RapidOCR

        detector = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, det_limit_type="max",
                            det_limit_side_len=640, det_thresh=0.2, det_box_thresh=0.4)
        self.ocr = detector.text_det
        self.redact = redact_subtitles
        model = project / "models/visual/face_detection_yunet_2023mar.onnx"
        self.detector = cv2.FaceDetectorYN.create(
            "onnx", np.frombuffer(model.read_bytes(), dtype=np.uint8),
            np.empty(0, dtype=np.uint8), (640, 480), 0.8, 0.3, 5000,
        )

    def crop(self, frame):
        import cv2

        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        sample = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        self.detector.setInputSize(size)
        _, faces = self.detector.detect(sample)
        if faces is None or not len(faces):
            return None
        # The biggest high-confidence face is the local counterpart of the
        # authors' OpenFace crop. OCR has already masked its source pixels.
        face = max(faces, key=lambda row: row[2] * row[3] * row[-1])
        x, y, face_width, face_height = face[:4] / scale
        if min(face_width, face_height) < 24:
            return None
        center_x, center_y = x + face_width / 2, y + face_height / 2
        radius = 0.68 * max(face_width, face_height)
        left, right = max(0, round(center_x - radius)), min(width, round(center_x + radius))
        top, bottom = max(0, round(center_y - radius)), min(height, round(center_y + radius))
        if left >= right or top >= bottom:
            return None
        crop = cv2.resize(frame[top:bottom, left:right], (224, 224), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


class _Encoder(nn.Module):
    """Keep the official `.model` checkpoint namespace for each encoder."""

    def __init__(self, model):
        super().__init__()
        self.model = model


class _Stage2(nn.Module):
    def __init__(self, models_path):
        super().__init__()
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

        qwen = AutoConfig.from_pretrained(models_path / "Qwen3-0.6B", local_files_only=True)
        clip = AutoConfig.from_pretrained(models_path / "clip-vit-base-patch16", local_files_only=True)
        hubert = AutoConfig.from_pretrained(models_path / "chinese-hubert-base", local_files_only=True)
        language_model = AutoModelForCausalLM.from_config(qwen, dtype=torch.bfloat16)
        qwen_layers = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                       "mlp.gate_proj", "mlp.down_proj", "mlp.up_proj")
        targets = [f"model.layers.{layer}.{module}" for layer in range(qwen.num_hidden_layers)
                   for module in qwen_layers]
        lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
                          lora_dropout=0.05, target_modules=targets)
        self.llama_model = get_peft_model(language_model, lora)
        self.visual_encoder = _Encoder(AutoModel.from_config(clip))
        self.acoustic_encoder = _Encoder(AutoModel.from_config(hubert))

        visual, audio, language = clip.projection_dim, hubert.hidden_size, qwen.hidden_size
        merged = max(visual, audio)
        self.image_llama_proj = nn.Linear(visual, language)
        self.video_attention_mlp = nn.Linear(visual, 1)
        self.affectgpt_proj = nn.Linear(visual, language)
        self.audio_attention_mlp = nn.Linear(audio, 1)
        self.audio_llama_proj = nn.Linear(audio, language)
        self.multi_video_embs = nn.Linear(visual, merged)
        self.multi_audio_embs = nn.Linear(audio, merged)
        self.attention_mlp = nn.Linear(2 * merged, merged)
        self.fc_att = nn.Linear(merged, 2)
        self.multi_llama_proj = nn.Linear(merged, language)

    def project_evidence(self, visual_pixels, audio_values):
        visual_summary, audio_summary = None, None
        tokens = {}
        if visual_pixels is not None:
            image_features = self.visual_encoder.model.get_image_features(pixel_values=visual_pixels)
            # Some Transformers versions return the projection in pooler_output.
            if not isinstance(image_features, torch.Tensor):
                image_features = image_features.pooler_output
            visual = image_features.unsqueeze(0)
            weights = self.video_attention_mlp(visual)
            tokens["<FaceHere>"] = self.affectgpt_proj((visual.transpose(1, 2) @ weights).squeeze(2))
            visual_summary = visual.mean(dim=1)
        if audio_values is not None:
            layers = self.acoustic_encoder.model(audio_values, output_hidden_states=True).hidden_states
            audio = torch.stack(layers[-4:]).mean(dim=0).mean(dim=1).unsqueeze(0)
            weights = self.audio_attention_mlp(audio)
            tokens["<AudioHere>"] = self.audio_llama_proj((audio.transpose(1, 2) @ weights).squeeze(2))
            audio_summary = audio.mean(dim=1)
        return {"tokens": tokens, "visual_summary": visual_summary, "audio_summary": audio_summary}

    def fuse_evidence(self, encoded, weights=None, omitted=None):
        weights = weights or {}
        tokens = {}
        for modality, token in (("visual", "<FaceHere>"), ("audio", "<AudioHere>")):
            if modality == omitted or token not in encoded["tokens"]:
                continue
            scale = weights.get(modality, 1.0)
            feature = encoded["tokens"][token]
            tokens[token] = feature if scale == 1.0 else feature * scale
        if "<FaceHere>" in tokens and "<AudioHere>" in tokens:
            video_summary = self.multi_video_embs(encoded["visual_summary"])
            audio_summary = self.multi_audio_embs(encoded["audio_summary"])
            mixture = self.fc_att(self.attention_mlp(torch.cat((video_summary, audio_summary), dim=1)))
            pair_scales = (weights.get("visual", 1.0), weights.get("audio", 1.0))
            if pair_scales != (1.0, 1.0):
                mixture = mixture * mixture.new_tensor(pair_scales)
            merged = torch.stack((video_summary, audio_summary), dim=2) @ mixture.unsqueeze(2)
            tokens["<MultiHere>"] = self.multi_llama_proj(merged.squeeze(2))
        return tokens

    def tokens(self, visual_pixels, audio_values):
        return self.fuse_evidence(self.project_evidence(visual_pixels, audio_values))


def _prompt(tokens, transcript):
    # Each clause mirrors the released multimodal format, without placeholders
    # for withheld evidence. The final instruction defines this project's labels.
    parts = ["###Human:"]
    if "<MultiHere>" in tokens:
        parts.append("The audio and video merged info is: <Multi><MultiHere></Multi>.")
    if "<AudioHere>" in tokens:
        parts.append("The audio content is as follows: <Audio><AudioHere></Audio>.")
    if "<FaceHere>" in tokens:
        parts.append("We uniformly sample faces from the video: <Video><FaceHere></Video>.")
    if transcript:
        # Subtitle strings are evidence. Neutralize any literal patch or role syntax.
        escaped = transcript.replace("<", "＜").replace(">", "＞").replace("###", "＃＃＃")
        parts.append(f"The subtitle of this video is: <Subtitle>{escaped}</Subtitle>.")
    parts.append("Please select the most likely sentiment label that can best describe the person's emotional state: "
                 "positive, negative, neutral. ###Assistant: ")
    return " ".join(parts)


def _load_state(checkpoint):
    archive = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    if archive.get("global_step") != 5000 or not isinstance(archive.get("model"), dict):
        raise ValueError("Expected the authors' complete 5000-step Stage 2 state dictionary")
    return archive["model"]


class LightMER:
    def __init__(self, assets_path, device="cuda", *, project=None, subtitle_mode="full"):
        from transformers import AutoImageProcessor, AutoTokenizer, Wav2Vec2FeatureExtractor
        from transformers.modeling_utils import no_init_weights
        from scripts.light_mer_subtitle import MODES

        if subtitle_mode not in MODES:
            raise ValueError(f"Unsupported subtitle mode: {subtitle_mode}")
        self.subtitle_mode = subtitle_mode
        assets = Path(assets_path).resolve()
        self.project = Path(project).resolve() if project is not None else assets.parents[3]
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The Light-MER benchmark requires the configured CUDA environment")
        models = assets / "models"
        self._faces = None
        self._quality_tokenizer = None
        self._language_path = models / "Qwen3-0.6B"
        # Strictly restore every persistent tensor. Skip the expensive random
        # initialization while retaining real rotary and position buffers.
        with no_init_weights():
            self.model = _Stage2(models)
        self.model.llama_model.get_base_model().tie_weights()
        self.model.load_state_dict(_load_state(assets / CHECKPOINT), strict=True)
        self.model = self.model.to(self.device).eval()
        self.model.llama_model = self.model.llama_model.merge_and_unload().eval()
        self.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(models / "Qwen3-0.6B", use_fast=False, local_files_only=True)
        self.tokenizer.bos_token = "<|im_start|>"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.add_tokens(list(PATCH_TOKENS), special_tokens=True)
        self.patch_ids = {token: self.tokenizer.convert_tokens_to_ids(token) for token in PATCH_TOKENS}
        # Mirror the released train-time separation of prompt and response
        # tokens. The fixed answer stem costs zero generated tokens.
        self.answer_stem = self.tokenizer(RESPONSE_STEM, add_special_tokens=False, return_tensors="pt").input_ids
        self.label_ids = {}
        for label in LABELS:
            ids = [self.tokenizer.encode(word, add_special_tokens=False)
                   for word in (" " + label, " " + label.capitalize())]
            if any(len(tokens) != 1 for tokens in ids):
                raise ValueError(f"Expected a single Qwen token for every output variant of {label}")
            self.label_ids[label] = tuple(dict.fromkeys(tokens[0] for tokens in ids))
        if len({token for ids in self.label_ids.values() for token in ids}) != sum(map(len, self.label_ids.values())):
            raise ValueError("The three label token sets must be disjoint")
        self.visual_processor = AutoImageProcessor.from_pretrained(
            models / "clip-vit-base-patch16", use_fast=False, local_files_only=True,
        )
        self.audio_processor = Wav2Vec2FeatureExtractor.from_pretrained(
            models / "chinese-hubert-base", local_files_only=True,
        )

    def _subtitle_indices(self, prompt, token_ids):
        from transformers import AutoTokenizer

        if self._quality_tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(self._language_path, use_fast=True, local_files_only=True)
            tokenizer.bos_token = "<|im_start|>"
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.add_tokens(list(PATCH_TOKENS), special_tokens=True)
            self._quality_tokenizer = tokenizer
        positions = self._quality_tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
        if positions.input_ids != token_ids:
            raise ValueError("The subtitle offset tokenizer does not match the classifier inputs")
        start = prompt.index("<Subtitle>") + len("<Subtitle>")
        end = prompt.index("</Subtitle>", start)
        return [index for index, (left, right) in enumerate(positions.offset_mapping)
                if start <= left < right <= end]

    def _classify(self, tokens, transcript, *, text_weight=1.0, head_capture=None):
        prompt = _prompt(tokens, transcript)
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False,
                                    return_tensors="pt").input_ids
        ids = torch.cat((prompt_ids, self.answer_stem), dim=1).to(self.device)
        if ids.shape[1] > 1024:
            raise ValueError("The provided transcript exceeds the model's 1024-token prompt limit")
        locations = {token: ids.eq(index) for token, index in self.patch_ids.items()}
        clean_ids = ids.clone()
        for token, mask in locations.items():
            if int(mask.sum()) != int(token in tokens):
                raise ValueError(f"Unexpected placement of Stage 2 modality token {token}")
            clean_ids.masked_fill_(mask, 0)
        lm = self.model.llama_model
        embeddings = lm.get_input_embeddings()(clean_ids)
        for token, feature in tokens.items():
            embeddings[locations[token]] = feature.to(embeddings.dtype)
        if transcript and text_weight != 1.0:
            indices = self._subtitle_indices(prompt, prompt_ids[0].tolist())
            if indices:
                embeddings[0, indices] *= text_weight
        hook = None
        if head_capture is not None:
            if transcript:
                head_capture["text_input"] = (prompt, prompt_ids, embeddings)

            def capture_context(_layer, args):
                # Qwen's LM-head pre-hook sees the single contextual hidden
                # vector selected by logits_to_keep, without retaining layers.
                head_capture["fused"] = args[0][0, -1].detach()

            hook = lm.lm_head.register_forward_pre_hook(capture_context)
        try:
            logits = lm(inputs_embeds=embeddings, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        finally:
            if hook is not None:
                hook.remove()
        label_logits = torch.stack([logits[list(self.label_ids[label])].logsumexp(dim=0) for label in LABELS])
        normalized = label_logits.softmax(dim=0).tolist()
        mass = (label_logits.logsumexp(dim=0) - logits.logsumexp(dim=0)).exp().item()
        if not all(np.isfinite(normalized)) or not np.isfinite(mass):
            raise ValueError("Stage 2 returned non-finite label scores")
        scores = dict(zip(LABELS, normalized, strict=True))
        return max(scores, key=scores.__getitem__), scores, mass

    def _materialize_head_features(self, tokens, transcript, capture):
        features = {name: tokens[token][0] for name, token in (("audio", "<AudioHere>"), ("visual", "<FaceHere>"))
                    if token in tokens}
        if transcript:
            prompt, ids, embeddings = capture["text_input"]
            try:
                indices = self._subtitle_indices(prompt, ids[0].tolist())
            except ValueError:
                indices = []
            if indices:
                features["text"] = embeddings[0, indices].float().mean(dim=0)
            else:
                # Token boundaries can straddle the subtitle delimiters.
                escaped = transcript.replace("<", "＜").replace(">", "＞").replace("###", "＃＃＃")
                field_ids = self.tokenizer(escaped, add_special_tokens=False, return_tensors="pt").input_ids
                if field_ids.shape[1] != 0:
                    text_embeddings = self.model.llama_model.get_input_embeddings()(field_ids.to(self.device))
                    features["text"] = text_embeddings[0].float().mean(dim=0)
        features["fused"] = capture["fused"]
        vectors = torch.stack(tuple(features.values())).detach().float().cpu().tolist()
        if not np.isfinite(vectors).all():
            raise ValueError("Frozen head features contain non-finite values")
        return dict(zip(features, vectors, strict=True))

    def classify_quality_view(self, encoded, text, evidence, media_preparation, pcm, transcript_source,
                              profile, *, omitted=None):
        from scripts.light_mer_quality import evidence_weights

        if omitted == "text":
            text = ""
        evidence = sorted(set(evidence) - {omitted})
        stages = {"quality_gate": 0.0, "classifier": 0.0}
        with timed(stages, "quality_gate"):
            weights, signals = evidence_weights(evidence, media_preparation, pcm if "audio" in evidence else None,
                                                transcript_source, profile)
        label, scores, mass = None, None, None
        if evidence:
            with timed(stages, "classifier"), torch.inference_mode():
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                    enabled=self.device.type == "cuda"):
                    tokens = self.model.fuse_evidence(encoded, weights, omitted=omitted)
                label, scores, mass = self._classify(tokens, text, text_weight=weights.get("text", 1.0))
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
        return {"label": label, "scores": scores, "raw_label_probability": mass, "evidence": evidence,
                "quality_weights": weights, "quality_signals": signals, "stages_s": stages}

    def _arbitrate(self, tokens, text, baseline, profile):
        from scripts.light_mer_arbitration import apply_arbitration, counterfactual_drop, filtered_tokens
        from scripts.light_mer_reliability import counterfactual_needed

        stages = baseline["stages_s"]
        stages["counterfactual_classifier"] = 0.0
        baseline["arbitration_performed"] = False
        if not counterfactual_needed(baseline):
            return baseline
        omitted = counterfactual_drop(baseline["evidence"], baseline["media_preparation"])
        if omitted is None:
            return baseline
        reduced_tokens = filtered_tokens(tokens, omitted)
        reduced_text = "" if omitted == "text" else text
        if not reduced_tokens and not reduced_text:
            return baseline

        try:
            with timed(stages, "counterfactual_classifier"), torch.inference_mode():
                label, scores, mass = self._classify(reduced_tokens, reduced_text)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
        except (ValueError, RuntimeError):
            return {**baseline, "arbitration_status": "review_unavailable"}
        alternate = {"label": label, "scores": scores, "raw_label_probability": mass, "dropped": omitted}
        result = apply_arbitration(baseline, alternate, profile)
        return {**result, "arbitration_performed": True, "arbitration_alternate_label": label,
                "arbitration_dropped": omitted}

    def _probe_progressive_views(self, tokens, transcript):
        has_audio = "<AudioHere>" in tokens
        has_visual = "<FaceHere>" in tokens
        inputs = []
        if transcript and (has_audio or has_visual):
            inputs.append(("text", {}, transcript, ["text"]))
            if has_audio and has_visual:
                inputs.append(("text_audio", {"<AudioHere>": tokens["<AudioHere>"]}, transcript, ["audio", "text"]))
        elif has_audio and has_visual:
            inputs.append(("audio", {"<AudioHere>": tokens["<AudioHere>"]}, "", ["audio"]))
        views = []
        with torch.inference_mode():
            for tier, available, text, evidence in inputs:
                start = perf_counter()
                label, scores, mass = self._classify(available, text)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                views.append({"tier": tier, "label": label, "scores": scores, "raw_label_probability": mass,
                              "evidence": evidence, "classifier_seconds": perf_counter() - start})
        return views

    def _prepare_visual(self, media_path, transcript, stages):
        meta = {"decoded_frames": 0, "face_frames": 0, "masked_text_boxes": 0}
        with timed(stages, "video_decode"):
            frames = _read_frames(media_path)
        meta["decoded_frames"] = len(frames)
        if not frames:
            return None, meta
        with timed(stages, "subtitle_mask"):
            if self._faces is None:
                self._faces = _FacePreparation(self.project)
            if self.subtitle_mode == "parallel":
                from scripts.light_mer_subtitle import parallel_redaction

                masked = parallel_redaction(frames, self._faces.ocr)
                meta.update(subtitle_redaction="parallel", subtitle_ocr_frames=len(frames), subtitle_reused_frames=0)
            elif self.subtitle_mode == "temporal" and transcript:
                from scripts.light_mer_subtitle import temporal_redaction

                masked, calls, reused = temporal_redaction(frames, self._faces.ocr)
                meta.update(subtitle_redaction="temporal", subtitle_ocr_frames=calls, subtitle_reused_frames=reused)
            else:
                # Missing text also withholds burned-in captions; apply
                # the original per-frame OCR path whenever text is absent.
                masked = [self._faces.redact(frame, self._faces.ocr) for frame in frames]
                if self.subtitle_mode == "temporal":
                    meta.update(subtitle_redaction="full", subtitle_ocr_frames=len(frames), subtitle_reused_frames=0)
            meta["masked_text_boxes"] = sum(boxes for _, boxes in masked)
        with timed(stages, "face_crop"):
            crops = [crop for frame, _ in masked if (crop := self._faces.crop(frame)) is not None]
            meta["face_frames"] = len(crops)
            pixels = crops + [crops[-1]] * (N_CLIPS - len(crops)) if crops else None
        return pixels, meta

    def predict(self, media_path, condition, transcript, *, decoded_audio=UNEVALUATED_AUDIO,
                arbitration_profile=None, quality_profile=None, transcript_source=None, evidence_sink=None,
                probe_views=False, head_features=False, prepared_cache=None):
        if condition not in MISSING:
            raise ValueError(f"Unsupported input condition: {condition}")
        if (arbitration_profile is not None or probe_views or head_features) and quality_profile is not None:
            raise ValueError("Quality weighting cannot be combined with arbitration, probes, or frozen head features")
        if prepared_cache is not None:
            bind_prepared_cache(media_path, prepared_cache, self.subtitle_mode)
        missing = MISSING[condition]
        text = (transcript or "").strip() if missing != "text" else ""
        pixels, acoustic = None, None
        evidence = ["text"] if text else []
        stages = dict(video_decode=0.0, subtitle_mask=0.0, face_crop=0.0,
                      audio_decode=0.0, input_preprocessing=0.0, model=0.0)
        meta = {"decoded_frames": 0, "face_frames": 0, "masked_text_boxes": 0}
        if missing != "visual":
            if prepared_cache is not None and "visual" in prepared_cache:
                pixels, cached_meta = prepared_cache["visual"]
                meta.update(cached_meta)
            else:
                pixels, meta = self._prepare_visual(media_path, text, stages)
                if prepared_cache is not None:
                    prepared_cache["visual"] = (pixels, dict(meta))
            if pixels is not None:
                evidence.append("visual")
        if missing != "audio":
            if decoded_audio is UNEVALUATED_AUDIO:
                if prepared_cache is not None and "audio" in prepared_cache:
                    acoustic = prepared_cache["audio"]
                else:
                    with timed(stages, "audio_decode"):
                        acoustic = decode_audio(media_path)
                    if prepared_cache is not None:
                        prepared_cache["audio"] = acoustic
            else:
                acoustic = decoded_audio
            if acoustic is not None:
                evidence.append("audio")
        if evidence_sink is not None and evidence:
            evidence_sink(pixels[:meta["face_frames"]] if pixels is not None else None, acoustic, text)
        gaps = sorted(set(("audio", "text", "visual")) - set(evidence) - {missing})
        if not evidence:
            result = {"label": None, "scores": None, "evidence": [], "stages_s": stages,
                      "fallback_reason": "no_usable_evidence", "media_preparation": meta}
            if head_features:
                result["head_features"] = {}
            return self._arbitrate({}, text, result, arbitration_profile) if arbitration_profile is not None else result
        pcm_for_quality = acoustic if quality_profile is not None else None
        with timed(stages, "input_preprocessing"):
            if pixels is not None:
                pixels = self.visual_processor(images=pixels, return_tensors="pt").pixel_values.to(self.device)
            if acoustic is not None:
                # The upstream wrapper passes the window matrix as one example,
                # normalizes it together, then removes the leading batch axis.
                clips = _audio_windows(acoustic)
                acoustic = self.audio_processor([clips], sampling_rate=SAMPLE_RATE,
                                                return_tensors="pt").input_values[0].to(self.device)
        capture = {} if head_features else None
        with timed(stages, "model"), torch.inference_mode():
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                if quality_profile is None:
                    tokens = self.model.tokens(pixels, acoustic)
                else:
                    encoded = self.model.project_evidence(pixels, acoustic)
            if quality_profile is None:
                if capture is None:
                    label, scores, mass = self._classify(tokens, text)
                else:
                    label, scores, mass = self._classify(tokens, text, head_capture=capture)
            else:
                result = self.classify_quality_view(encoded, text, evidence, meta, pcm_for_quality,
                                                    transcript_source, quality_profile)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        if quality_profile is not None:
            stages.update(result.pop("stages_s"))
            return {**result, "stages_s": stages, "media_preparation": meta,
                    "fallback_reason": "unavailable_" + "+".join(gaps) if gaps else None}
        result = {"label": label, "scores": scores, "raw_label_probability": mass,
                  "evidence": sorted(evidence), "stages_s": stages, "media_preparation": meta,
                  "fallback_reason": "unavailable_" + "+".join(gaps) if gaps else None}
        if capture is not None:
            with timed(stages, "head_features"), torch.inference_mode():
                result["head_features"] = self._materialize_head_features(tokens, text, capture)
        if probe_views:
            with timed(stages, "progressive_probe"):
                result["progressive_views"] = self._probe_progressive_views(tokens, text)
        return self._arbitrate(tokens, text, result, arbitration_profile) if arbitration_profile is not None else result
