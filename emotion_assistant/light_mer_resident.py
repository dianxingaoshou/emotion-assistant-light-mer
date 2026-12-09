"""Private stdio transport for the resident Light-MER desktop worker."""

import json
import os
from queue import Empty, Queue
import subprocess
from threading import Thread
from time import monotonic
from uuid import uuid4


def _read_worker(pipe, results):
    try:
        for line in pipe:
            results.put(line)
    finally:
        results.put(None)


def _dispose(process):
    try:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return
    for stream in (process.stdin, process.stdout):
        if stream is not None:
            stream.close()


class LightMERResident:
    """One in-flight request in the caller's serialized desktop inference slot."""

    def __init__(self, command, *, cwd):
        self.command = tuple(command)
        self.cwd = cwd
        self.process = None
        self.results = None

    def _start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        self.results = Queue()
        self.process = subprocess.Popen(self.command, cwd=self.cwd, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        encoding="utf-8", errors="strict", bufsize=1,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
        Thread(target=_read_worker, args=(self.process.stdout, self.results), daemon=True).start()

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            Thread(target=_dispose, args=(process,), daemon=True).start()

    def infer(self, request, *, deadline, cancelled):
        if cancelled() or monotonic() >= deadline:
            return None
        try:
            self._start()
            request_id = uuid4().hex
            self.process.stdin.write(json.dumps({**request, "id": request_id}, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            while not cancelled() and (remaining := deadline - monotonic()) > 0:
                try:
                    line = self.results.get(timeout=min(remaining, .05))
                except Empty:
                    continue
                if line is None:
                    raise OSError("Resident Light-MER process exited")
                reply = json.loads(line)
                if reply.get("id") != request_id or not isinstance(reply.get("result"), dict):
                    raise ValueError("Mismatched resident Light-MER response")
                if not cancelled() and monotonic() < deadline:
                    return reply["result"]
                break
        except (OSError, ValueError):
            self.close()
            raise
        self.close()
        return None
