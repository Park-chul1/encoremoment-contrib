"""A model in its own process and Python environment: bytes of a fixed size in, one JSON line out.

The worker script prints ``ready`` once its model is loaded, then answers every input with one line.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path


class Worker:
    ready_messages = (b"ready\n",)

    def __init__(self, python, script: str, *args, what: str) -> None:
        """``script``: a file next to this one. ``what`` names the model in errors."""
        self.what = what
        self.lock = threading.Lock()
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["MPLBACKEND"] = "Agg"  # MediaPipe imports matplotlib; a notebook's backend is not installed here
        self.process = subprocess.Popen(
            [str(python), "-u", str(Path(__file__).with_name(script)), *map(str, args)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.startup_message = self.process.stdout.readline()
        if self.startup_message not in self.ready_messages:
            self.close()
            raise RuntimeError(f"{what} failed to start")

    @property
    def ready(self) -> bool:
        return self.process.poll() is None

    def ask(self, data: bytes):
        with self.lock:
            try:
                self.process.stdin.write(data)
                self.process.stdin.flush()
                line = self.process.stdout.readline()
            except BrokenPipeError:
                line = b""
            if not line:
                raise RuntimeError(f"{self.what} worker stopped")
            return json.loads(line)

    def close(self) -> None:
        self.process.terminate()
        self.process.wait()
        try:
            self.process.stdin.close()
        except BrokenPipeError:  # input the worker did not live to read
            pass
        self.process.stdout.close()
