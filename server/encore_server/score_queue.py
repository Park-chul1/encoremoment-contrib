"""Short-lived scoring jobs. Session order, fusion, cursors and FINAL commits stay in the API."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
import signal
from threading import Event
from uuid import uuid4

from .audio import WINDOW_SAMPLES
from .models import tagged
from .profiles import SERVER, close
from .vision import RGB_BYTES

GROUP = "inference"
TIMEOUT = 5
LIMIT = 96  # per modality, including pending deliveries
SIZES = {"audio": 2 * WINDOW_SAMPLES, "face": RGB_BYTES}

# Media has its own TTL, even when all workers are stopped. The stream holds references only.
SUBMIT = """
if redis.call('XLEN', KEYS[1]) >= tonumber(ARGV[3]) then return 0 end
redis.call('SET', KEYS[2], ARGV[1], 'EX', ARGV[2])
return redis.call('XADD', KEYS[1], '*', 'job', ARGV[4])
"""
# A reclaimed delivery can race its first worker. Only the first live completion publishes.
FINISH = """
if redis.call('DEL', KEYS[2]) == 1 then
    redis.call('RPUSH', KEYS[3], ARGV[3])
    redis.call('EXPIRE', KEYS[3], ARGV[4])
end
redis.call('XACK', KEYS[1], ARGV[1], ARGV[2])
redis.call('XDEL', KEYS[1], ARGV[2])
return 1
"""


class InferenceUnavailable(RuntimeError):
    pass


def connection():
    from redis import Redis
    return Redis.from_url(os.environ["ENCORE_REDIS_URL"], socket_connect_timeout=2,
                          socket_timeout=TIMEOUT + 2, retry_on_timeout=False)


class ScoreQueue:
    def __init__(self, db, kind, model_name):
        self.db = db
        self.kind = kind
        self.name = model_name
        self.stream = f"encore:v1:{kind}"
        self.heartbeat = self.stream + ":ready"

    def available(self):
        from redis.exceptions import RedisError
        try:
            return self.db.get(self.heartbeat) == self.name.encode()
        except RedisError:
            return False

    def __call__(self, data):
        from redis.exceptions import RedisError
        if len(data) != SIZES[self.kind]:
            raise ValueError(f"invalid {self.kind} input size")
        job = self.stream + ":" + uuid4().hex
        try:
            accepted = self.db.eval(SUBMIT, 2, self.stream, job, data, TIMEOUT, LIMIT, job)
            if not accepted:
                raise InferenceUnavailable("score queue full")
            reply = self.db.blpop(job + ":reply", timeout=TIMEOUT)
        except RedisError as exc:
            raise InferenceUnavailable("score queue unavailable") from exc
        if reply is None:
            raise InferenceUnavailable("score job timed out")
        result = json.loads(reply[1])
        if "scores" not in result:
            raise InferenceUnavailable("inference worker failed")
        return result["scores"]

    def serve(self, model, stop):
        from redis.exceptions import ResponseError
        try:
            self.db.xgroup_create(self.stream, GROUP, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        consumer = uuid4().hex
        cursor = "0-0"
        limit = getattr(model, "max_batch", 1) if self.kind == "audio" else 1
        while not stop.is_set():
            if not getattr(model, "ready", True):
                raise RuntimeError(f"{self.kind} model stopped")
            self.db.set(self.heartbeat, model.name, ex=4)
            cursor, jobs, *_ = self.db.xautoclaim(self.stream, GROUP, consumer, 1000, cursor, count=limit)
            if not jobs:
                # COUNT is an upper bound. A blocked read wakes on the first available job.
                batch = self.db.xreadgroup(GROUP, consumer, {self.stream: ">"}, count=limit, block=500)
                jobs = batch[0][1] if batch else []
            if jobs:
                self._score_jobs(model, jobs, limit)

    def _score_jobs(self, model, jobs, limit):
        keys = [fields[b"job"] for _, fields in jobs]
        values = self.db.mget(keys)
        pending = []
        windows = []
        for (entry, _), key, data in zip(jobs, keys, values, strict=True):
            if data is None or len(data) != SIZES[self.kind]:
                self._finish(entry, key, {"error": "expired" if data is None else "invalid input size"})
            else:
                pending.append((entry, key))
                windows.append(data)
        if not windows:
            return
        try:
            scores = model.score_batch(windows) if limit > 1 else [model(windows[0])]
            if len(scores) != len(pending):
                raise ValueError("wrong number of scores")
        except (RuntimeError, ValueError, OSError):
            for entry, key in pending:
                self._finish(entry, key, {"error": "model failed"})
            return
        for (entry, key), score in zip(pending, scores, strict=True):
            self._finish(entry, key, {"scores": score})

    def _finish(self, entry, job, result):
        self.db.eval(FINISH, 3, self.stream, job, job + b":reply", GROUP, entry,
                     json.dumps(result, allow_nan=False), TIMEOUT)


def queues(db):
    return (ScoreQueue(db, "audio", tagged("ast-lora", SERVER.files["ast-lora.safetensors"])),
            ScoreQueue(db, "face", tagged("convnext-face", SERVER.files["convnext.onnx"])))


def main():
    parser = argparse.ArgumentParser(description="Run V1 scoring workers via Redis Streams")
    parser.add_argument("--models", default="/bundle")
    args = parser.parse_args()
    db = connection()
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    audio, face = SERVER.load(args.models, ast_python="/opt/ast/bin/python", ast_device="cuda:0",
                              face_python="/opt/face/bin/python", face_device="cuda")
    try:
        print(f"GPU worker ready: {audio.name}, {face.name}", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(queue.serve, model, stop) for queue, model in zip(queues(db), (audio, face))]
            try:
                done, _ = wait(tasks, return_when=FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                stop.set()
    finally:
        close(face)
        close(audio)
        db.close()


if __name__ == "__main__":
    main()
