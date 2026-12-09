"""Serve the desktop's Light-MER and frozen legacy teacher in one CUDA worker."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import sys

from emotion_assistant.paths import RUNTIME
from emotion_assistant.light_mer_paths import LIGHT_MER_ASSETS, LIGHT_MER_HEAD_PROFILE, SHARED_MODEL_DEPS
from scripts.desktop_light_mer_runtime import CONDITIONS, STAGE_SHA256, WorkerSession, infer_media


HEAD_SHA256 = "7be9ad1b792b23df3950383236539ca855fde39a9d1376c8eb42f5e16cb7efa5"
LEGACY_MODEL = "legacy-omni-frozen-fusion"
OMNI_RECEIPT_SHA256 = "045872f0569406c1e51fabe1e403b94ee36b69a41a7af97497149244ce6f83b8"


class DesktopWorker:
    def __init__(self, assets, device, subtitle_mode, teacher_runtime):
        self.assets = assets
        self.device = device
        self.teacher_runtime = teacher_runtime
        self.light = WorkerSession(subtitle_mode)
        self.head = None
        self.teacher = None

    def light_prediction(self, media, condition, request):
        head_profile = None
        if request.get("guarded_head") is True:
            try:
                if self.head is None:
                    raw = LIGHT_MER_HEAD_PROFILE.read_bytes()
                    if sha256(raw).hexdigest() != HEAD_SHA256:
                        raise ValueError("Frozen Light-MER head changed")
                    profile = json.loads(raw)
                    if profile.get("model_sha256") != STAGE_SHA256:
                        raise ValueError("Frozen head belongs to another Stage 2 checkpoint")
                    self.head = profile
                head_profile = self.head
            except (OSError, ValueError):
                pass
        return infer_media(
            media, assets=self.assets, device=self.device, session=self.light, condition=condition,
            transcript_file=Path(request["transcript"]) if request.get("transcript") else None,
            evidence_output=Path(request["evidence_output"]) if request.get("evidence_output") else None,
            probe_views=request.get("probe_views") is True, head_profile=head_profile,
        )

    def legacy_prediction(self, media, condition, transcript):
        if condition == "no_text":
            transcript = None
        elif not isinstance(transcript, str):
            raise ValueError("The combined desktop route must supply the same fixed transcript")
        if self.teacher is None:
            receipt = self.teacher_runtime / "omni-3b/verified-model.json"
            if sha256(receipt.read_bytes()).hexdigest() != OMNI_RECEIPT_SHA256:
                raise ValueError("Old teacher checkpoint receipt changed")
            from scripts.light_mer_legacy_teacher import LegacyTeacher

            self.teacher = LegacyTeacher(self.teacher_runtime, use_semantic_embeddings=False)
        return self.teacher.predict_media(media, condition, transcript=transcript)

    def predict(self, request):
        condition = request.get("condition", "complete")
        if condition not in CONDITIONS:
            raise ValueError("Unrecognized input condition")
        media = Path(request["media"])
        operation = request.get("operation", "light")
        if operation == "light":
            return self.light_prediction(media, condition, request)
        if operation == "legacy":
            try:
                return self.legacy_prediction(media, condition, request.get("transcript"))
            except (ArithmeticError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
                return {"model": LEGACY_MODEL, "status": "unavailable", "label": None, "scores": None,
                        "used_modalities": [], "reasons": ["旧教师资产或推理环境不可用。"]}
        raise ValueError("Unrecognized desktop inference operation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", required=True)
    parser.add_argument("--assets", type=Path, default=LIGHT_MER_ASSETS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--subtitle-mode", choices=("full", "parallel"), default="parallel")
    parser.add_argument("--teacher-runtime", type=Path, default=RUNTIME / "chsims-teacher")
    args = parser.parse_args()
    if SHARED_MODEL_DEPS.is_dir() and str(SHARED_MODEL_DEPS) not in sys.path:
        sys.path.append(str(SHARED_MODEL_DEPS))
    worker = DesktopWorker(args.assets, args.device, args.subtitle_mode, args.teacher_runtime)
    wire = sys.stdout
    for line in sys.stdin:
        request_id = None
        try:
            request = json.loads(line)
            request_id = request["id"]
            with redirect_stdout(sys.stderr):
                result = worker.predict(request)
            response = {"id": request_id, "result": result}
        except (TypeError, ValueError, OSError, KeyError, RuntimeError) as exc:
            print(f"Desktop inference request failed: {type(exc).__name__}", file=sys.stderr)
            response = {"id": request_id, "error": "resident_request_failed"}
        wire.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n")
        wire.flush()


if __name__ == "__main__":
    main()
