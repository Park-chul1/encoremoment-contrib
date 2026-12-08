"""Integration with disposable Redis and PostgreSQL services (CI supplies the two URLs)."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid

import pytest

from encore_server.history import PostgresHistory
from encore_server.models import LoudnessModel
from encore_server.score_queue import GROUP, LIMIT, SIZES, SUBMIT, InferenceUnavailable, ScoreQueue
from encore_server.server import EncoreServer, serve_in_thread

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def queue():
    url = os.environ.get("ENCORE_TEST_REDIS_URL")
    if not url:
        pytest.skip("set ENCORE_TEST_REDIS_URL to a disposable Redis 7 database")
    import redis
    db = redis.Redis.from_url(url, socket_timeout=7)
    queue = ScoreQueue(db, "audio", LoudnessModel.name)
    queue.stream += ":" + uuid.uuid4().hex
    queue.heartbeat = queue.stream + ":ready"
    yield queue
    for key in db.scan_iter(queue.stream + "*"):
        db.delete(key)
    db.close()


def test_reclaim_and_bound(queue):
    db = queue.db
    db.xgroup_create(queue.stream, GROUP, id="0", mkstream=True)
    job = queue.stream + ":fixture"
    data = bytes(SIZES["audio"])
    db.eval(SUBMIT, 2, queue.stream, job, data, 10, LIMIT, job)
    dead = db.xreadgroup(GROUP, "dead-worker", {queue.stream: ">"})
    assert dead
    stop = threading.Event()
    with ThreadPoolExecutor() as pool:
        worker = pool.submit(queue.serve, LoudnessModel(), stop)
        try:
            reply = db.blpop(job + ":reply", timeout=4)
            assert json.loads(reply[1])["scores"] == LoudnessModel()(data)
            assert not db.exists(job)
            assert db.xpending(queue.stream, GROUP)["pending"] == 0
            assert db.xlen(queue.stream) == 0
        finally:
            stop.set()
            worker.result(timeout=3)
    for _ in range(LIMIT):
        db.xadd(queue.stream, {"job": "expired"})
    with pytest.raises(InferenceUnavailable, match="full"):
        queue(data)


def test_websocket_redis_postgres(queue, tmp_path, monkeypatch):
    dsn = os.environ.get("ENCORE_TEST_POSTGRES_URL")
    if not dsn:
        pytest.skip("set ENCORE_TEST_POSTGRES_URL to a disposable PostgreSQL database")
    import psycopg
    monkeypatch.setenv("ENCORE_HISTORY_OUTBOX", str(tmp_path / "outbox.db"))
    with psycopg.connect(dsn) as db:
        db.execute((ROOT / "server/sql/001_reaction_events.sql").read_text())
    stop = threading.Event()
    with ThreadPoolExecutor() as pool:
        worker = pool.submit(queue.serve, LoudnessModel(), stop)
        try:
            app = EncoreServer(queue, history=PostgresHistory(dsn))
            url, stop_api = serve_in_thread(app)
            try:
                output = subprocess.check_output([sys.executable, "deploy/smoke.py", "--server", url],
                                                 cwd=ROOT, text=True, timeout=45)
                result = json.loads(output)
                assert len(result["final_event_ids"]) == 1
            finally:
                stop_api()
            with psycopg.connect(dsn) as db:
                rows = db.execute("SELECT event_id,event->>'phase' FROM reaction_events WHERE session_id=%s",
                                  (result["session_id"],)).fetchall()
            assert rows == [(result["final_event_ids"][0], "FINAL")]
            assert queue.db.xinfo_stream(queue.stream)["entries-added"] > 0
            assert queue.db.xlen(queue.stream) == 0
        finally:
            stop.set()
            worker.result(timeout=3)


def test_gpu_worker_batches_backlog_and_matches_replies_after_expiry(queue):
    db = queue.db
    keys = [queue.stream + f":test-{i}" for i in range(12)]
    for i, key in enumerate(keys):
        data = b"bad size" if i == 2 else bytes([i]) * SIZES["audio"]
        db.eval(SUBMIT, 2, queue.stream, key, data, 10, LIMIT, key)
    db.delete(keys[1])
    batches = []

    class Gpu:
        name = "ast-test"
        max_batch = 8

        def score_batch(self, windows):
            values = [w[0] for w in windows]
            batches.append(values)
            return [{"value": i} for i in values]

    stop = threading.Event()
    with ThreadPoolExecutor() as pool:
        worker = pool.submit(queue.serve, Gpu(), stop)
        try:
            for i, key in enumerate(keys):
                if i == 1:
                    continue  # expired callers cannot receive a late reply
                reply = db.blpop(key + ":reply", timeout=4)
                expected = {"error": "invalid input size"} if i == 2 else {"scores": {"value": i}}
                assert json.loads(reply[1]) == expected
            assert batches == [[0, 3, 4, 5, 6, 7], [8, 9, 10, 11]]
            assert not db.exists(keys[1] + ":reply")
            assert db.xpending(queue.stream, GROUP)["pending"] == db.xlen(queue.stream) == 0
        finally:
            stop.set()
            worker.result(timeout=3)
