"""Reaction models: one 0.975 s window of 16 kHz PCM16 in, a confidence per reaction out.

``YamnetModel`` is the real one (R2). It needs TensorFlow (see
server/requirements-yamnet.txt) and is loaded once per server process.
``AstModel`` is the fine-tuned AST of the ``server`` profile (profiles.py). It
runs in its own process and environment (ast_worker.py).
``LoudnessModel`` is a stand-in for working on the pipeline without
TensorFlow: any loud sound counts as laughter. It is not a reaction model,
and its name says so in every event's ``source.model``.

A model loaded from files names its weights: ``google/yamnet/1@sha256:`` and
the first 16 hex digits of ``sha256_tree`` over the SavedModel directory, so
an event shows which weights produced it. The full digest is in the startup log.
"""

from __future__ import annotations

import csv
import hashlib
import os
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from threading import Condition

from .audio import WINDOW_SAMPLES, rms_db
from .worker import Worker

SHORT_DIGEST = 16  # hex digits in a model name; the full 64 are logged at startup


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_tree(root: str | Path) -> str:
    """SHA-256 of a model directory: the same as, inside it,
    ``find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum``."""
    root = Path(root)
    files = sorted(("./" + p.relative_to(root).as_posix()).encode()
                   for p in root.rglob("*") if p.is_file() and not p.is_symlink())
    if not files:
        raise FileNotFoundError(f"{root}: no model files")
    listing = b"".join(sha256_file(root / name[2:].decode()).encode() + b"  " + name + b"\n" for name in files)
    return hashlib.sha256(listing).hexdigest()


def tagged(name: str, digest: str) -> str:
    """The name events carry for weights with this digest."""
    return f"{name}@sha256:{digest[:SHORT_DIGEST]}"


# YAMNet (AudioSet) display names that make up each contract reaction.
YAMNET_CLASSES = {
    "laughter": ("Laughter", "Baby laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"),
    "scream": ("Screaming",),
    "gasp": ("Gasp",),
    "cheering": ("Cheering",),
    "applause": ("Applause", "Clapping"),
}
YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"


class LoudnessModel:
    name = "loudness-standin"

    def __init__(self, quiet_db: float = -45.0, loud_db: float = -15.0) -> None:
        self.quiet_db, self.loud_db = quiet_db, loud_db

    def __call__(self, pcm: bytes) -> dict[str, float]:
        level = (rms_db(pcm) - self.quiet_db) / (self.loud_db - self.quiet_db)
        return {"laughter": min(max(level, 0.0), 1.0), "scream": 0.0, "gasp": 0.0}


class YamnetModel:
    name = "google/yamnet/1"

    def __init__(self, handle: str = YAMNET_HANDLE, cache_dir: str | Path | None = None, name: str | None = None) -> None:
        """``name``: what events call it, when it is not the published YAMNet."""
        if cache_dir is not None:
            os.environ.setdefault("TFHUB_CACHE_DIR", str(cache_dir))
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # CPU host
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import numpy as np
        import tensorflow_hub as hub

        self._np = np
        path = hub.resolve(handle)  # the local SavedModel directory; downloads it on first use
        self.sha256 = sha256_tree(path)
        self.name = tagged(name or type(self).name, self.sha256)
        self._model = hub.load(path)
        with open(self._model.class_map_path().numpy().decode(), newline="") as f:
            labels = [row["display_name"] for row in csv.DictReader(f)]
        self.labels = labels
        missing = [n for names in YAMNET_CLASSES.values() for n in names if n not in labels]
        if missing:
            raise RuntimeError(f"YAMNet class map has no {missing}")
        self._index = {r: [labels.index(n) for n in names] for r, names in YAMNET_CLASSES.items()}

    def class_scores(self, pcm: bytes):
        """Every class's score for one window, in class-map order (``self.labels``)."""
        np = self._np
        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        scores, _, _ = self._model(waveform)
        return scores.numpy().max(axis=0)  # a 0.975 s window is one YAMNet frame

    def from_class_scores(self, frame) -> dict[str, float]:
        """One score per reaction: the highest among its classes (``YAMNET_CLASSES``)."""
        return {r: float(frame[idx].max()) for r, idx in self._index.items()}

    def __call__(self, pcm: bytes) -> dict[str, float]:
        return self.from_class_scores(self.class_scores(pcm))


class AstModel(Worker):
    """The fine-tuned AST (``weights``: the published model's folder, ``adapter``: ast-lora.safetensors).

    ``device`` ``cpu-int8`` runs ast-int8.onnx from the adapter's folder instead (server/tools/ast_int8.py); events
    then name that file, so int8 scores are never taken for the measured fp32 ones.
    """

    ready_messages = (b"ready\n", b"ready-batch\n")
    MAX_BATCH = 8

    def __init__(self, python, weights, adapter, device: str = "auto") -> None:
        if device == "cpu-int8":
            self.sha256 = sha256_file(Path(adapter).with_name("ast-int8.onnx"))
            self.name = tagged("ast-lora-int8", self.sha256)
        else:
            self.sha256 = sha256_file(adapter)
            self.name = tagged("ast-lora", self.sha256)
        super().__init__(python, "ast_worker.py", weights, adapter, device, self.MAX_BATCH, what="AST")
        self.max_batch = self.MAX_BATCH if self.startup_message == b"ready-batch\n" else 1
        self._condition = Condition()
        self._pending = deque()
        self._busy = False

    def score_batch(self, windows):
        if not 1 <= len(windows) <= self.max_batch or any(len(w) != 2 * WINDOW_SAMPLES for w in windows):
            raise ValueError("invalid AST batch size or PCM window")
        if self.max_batch == 1:
            return [self.ask(windows[0])]
        scores = self.ask(bytes([len(windows)]) + b"".join(windows))
        if isinstance(scores, dict) and "error" in scores:
            raise RuntimeError(scores["error"])
        if not isinstance(scores, list) or len(scores) != len(windows):
            raise ValueError("AST worker returned the wrong number of scores")
        return scores

    def __call__(self, pcm: bytes) -> dict[str, float]:
        if self.max_batch == 1:
            return self.score_batch([pcm])[0]
        if len(pcm) != 2 * WINDOW_SAMPLES:
            raise ValueError("invalid AST PCM window")
        # Direct V1 sessions call concurrently. The oldest waiting caller dispatches
        # whatever has accumulated while the GPU was busy, without a batching timer.
        reply = Future()
        with self._condition:
            self._pending.append((pcm, reply))
            self._condition.wait_for(
                lambda: reply.done() or (not self._busy and self._pending[0][1] is reply)
            )
            if reply.done():
                return reply.result()
            self._busy = True
            batch = [self._pending.popleft() for _ in range(min(len(self._pending), self.max_batch))]
        try:
            scores = self.score_batch([data for data, _ in batch])
        except BaseException as exc:
            for _, future in batch:
                future.set_exception(exc)
        else:
            for (_, future), score in zip(batch, scores, strict=True):
                future.set_result(score)
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()
        return reply.result()


def load_model(name: str, *, yamnet_path: str | None = None):
    if name == "yamnet":
        return YamnetModel(handle=yamnet_path or YAMNET_HANDLE)
    if name == "loudness":
        return LoudnessModel()
    raise ValueError(f"unknown model {name!r}; use yamnet or loudness")
