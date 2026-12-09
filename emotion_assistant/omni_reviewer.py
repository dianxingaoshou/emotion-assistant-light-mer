"""Private resident Qwen reviewer with a caller-enforced deadline."""

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from queue import SimpleQueue
import subprocess
import threading
from time import monotonic
from uuid import uuid4

from .paths import ROOT, RUNTIME, STATE_ROOT


LABELS = {"negative", "neutral", "positive"}
CHOICES = LABELS | {"abstain"}
EVIDENCE = {"audio", "text", "visual"}
WORKER_SCRIPT = ROOT / "scripts" / "light_mer_omni_worker.py"


def reviewer_command():
    venv = RUNTIME / "chsims-teacher" / "venv"
    interpreter = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return [str(interpreter), "-u", "-X", "utf8", str(WORKER_SCRIPT)]


def _stop_process(process):
    try:
        process.kill()
        process.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        pass
    for handle in (process.stdin, process.stdout):
        if handle is not None and process.poll() is not None:
            try:
                handle.close()
            except OSError:
                pass


def _reap_requested_processes(requests):
    while (process := requests.get()) is not None:
        _stop_process(process)


@dataclass
class _Operation:
    evidence: str | None
    deadline: float = math.inf
    done: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    result: dict | None = None


def _validate_response(reply, request_id):
    if reply.get("id") != request_id:
        raise ValueError("Unexpected reviewer response ID")
    status = reply["status"]
    if status not in {"ok", "abstain", "timeout", "error"}:
        raise ValueError("Unexpected reviewer response")
    label = reply.get("label")
    if (status == "ok" and label not in LABELS) or (status != "ok" and label is not None):
        raise ValueError("Invalid reviewer label")
    scores = reply.get("scores")
    if scores is not None and (set(scores) != CHOICES or not all(
            isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1 for value in scores.values())
            or not math.isclose(sum(scores.values()), 1, abs_tol=1e-5)):
        raise ValueError("Invalid reviewer probabilities")
    if status == "ok" and (scores is None or scores[label] != max(scores.values())):
        raise ValueError("Reviewer label disagrees with its distribution")
    if status == "abstain" and scores is not None and scores["abstain"] != max(scores.values()):
        raise ValueError("Reviewer abstention disagrees with its distribution")
    seen = reply.get("seen", [])
    if not isinstance(seen, list) or not set(seen) <= EVIDENCE or len(set(seen)) != len(seen):
        raise ValueError("Invalid reviewer evidence")
    mass = reply.get("options_mass")
    if mass is not None and (not isinstance(mass, (float, int)) or not math.isfinite(mass) or not 0 <= mass <= 1):
        raise ValueError("Invalid reviewer option mass")
    result = {"status": status, "label": label, "scores": scores, "seen": seen, "options_mass": mass}
    elapsed = reply.get("worker_seconds")
    if isinstance(elapsed, (float, int)) and math.isfinite(elapsed) and elapsed >= 0:
        result["worker_seconds"] = elapsed
    return result


class OmniReviewer:
    """Start once; use one active request; abandon a late or cancelled response.

    The deadline is absolute in time.monotonic() units. Neither pipe operations
    nor process termination run on the caller's thread.
    """

    def __init__(self, command=None, *, cwd=ROOT):
        self._command = reviewer_command() if command is None else list(command)
        self._cwd = Path(cwd)
        self._lock = threading.Lock()
        self._process = None
        self._active = None
        self._ready = False
        self._closed = False
        self._operations = SimpleQueue()
        self._stops = SimpleQueue()
        threading.Thread(target=self._serve, daemon=True).start()
        threading.Thread(target=_reap_requested_processes, args=(self._stops,), daemon=True).start()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def ready(self):
        with self._lock:
            return self._ready and self._process is not None and self._process.poll() is None

    def _start_operation(self, operation):
        self._active = operation
        self._operations.put(operation)

    def start(self):
        """Schedule warmup and return immediately."""
        with self._lock:
            if self._closed or self._active is not None:
                return
            if self._process is not None and self._process.poll() is None:
                return
            self._discard_process()
            self._start_operation(_Operation(None))

    def wait_ready(self, *, deadline):
        """Wait for the scheduled warmup without cancelling it on timeout."""
        if not math.isfinite(deadline):
            return False
        while monotonic() < deadline:
            self.start()
            with self._lock:
                if self._ready and self._process is not None and self._process.poll() is None:
                    return monotonic() < deadline
                operation = self._active
            if operation is None:
                return False
            if not operation.done.wait(max(0, deadline - monotonic())):
                return False
            if operation.evidence is None:
                return self.ready and monotonic() < deadline
        return False

    def _discard_process(self):
        process, self._process = self._process, None
        self._ready = False
        if process is not None:
            self._stops.put(process)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._active is not None:
                self._active.cancelled.set()
            self._discard_process()
            self._operations.put(None)
            self._stops.put(None)

    def _abort(self, operation):
        operation.cancelled.set()
        with self._lock:
            if self._active is operation:
                self._discard_process()

    def review(self, evidence_path, *, deadline, cancelled=None):
        started = monotonic()

        def finish(status):
            return {"status": status, "label": None, "scores": None, "seen": [], "options_mass": None,
                    "seconds": monotonic() - started}

        if not math.isfinite(deadline) or deadline <= started:
            return finish("timeout")
        if cancelled is not None and cancelled():
            return finish("cancelled")
        with self._lock:
            if self._closed:
                return finish("closed")
            if self._active is not None:
                return finish("warming" if self._active.evidence is None else "busy")
            if not self._ready or self._process is None or self._process.poll() is not None:
                self._discard_process()
                self._start_operation(_Operation(None))
                return finish("warming")
            operation = _Operation(str(evidence_path), deadline)
            self._start_operation(operation)
        while (remaining := deadline - monotonic()) > 0:
            if cancelled is not None and cancelled():
                self._abort(operation)
                return finish("cancelled")
            if operation.cancelled.is_set():
                return finish("closed")
            if operation.done.wait(min(remaining, 0.025)) and monotonic() < deadline:
                if cancelled is not None and cancelled():
                    return finish("cancelled")
                if operation.cancelled.is_set():
                    return finish("closed")
                result = operation.result or {"status": "error"}
                return {**finish(result["status"]), **result}
        self._abort(operation)
        return finish("timeout")

    def _spawn(self, operation):
        if operation.cancelled.is_set():
            return
        process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                   cwd=self._cwd, env={**os.environ, "EMOTION_ASSISTANT_STATE_ROOT": str(STATE_ROOT)},
                                   encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with self._lock:
            abandoned = self._closed or operation.cancelled.is_set()
            if not abandoned:
                self._process = process
        if abandoned:
            _stop_process(process)
            return
        reply = json.loads(process.stdout.readline(65_536))
        if reply.get("kind") != "ready":
            raise ValueError("Reviewer warmup failed")
        with self._lock:
            if self._process is process:
                self._ready = True

    def _serve(self):
        while (operation := self._operations.get()) is not None:
            self._run(operation)

    def _run(self, operation):
        try:
            with self._lock:
                process = self._process
            if operation.evidence is None:
                self._spawn(operation)
            elif process is not None and not operation.cancelled.is_set() and monotonic() < operation.deadline:
                request_id = uuid4().hex
                request = {"id": request_id, "evidence": operation.evidence, "deadline": operation.deadline}
                process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
                process.stdin.flush()
                reply = json.loads(process.stdout.readline(65_536))
                operation.result = _validate_response(reply, request_id)
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            operation.result = {"status": "error"}
            with self._lock:
                self._discard_process()
        finally:
            with self._lock:
                self._active = None
            operation.done.set()
