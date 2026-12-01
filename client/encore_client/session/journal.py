"""SQLite delivery history for one desktop session. Media never enters this writer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import sys
import time


class SessionJournal:
    """Serialize occasional metadata writes off the capture/UI thread; close drains the queue."""

    def __init__(self, path: Path, session_id: str):
        self.path = Path(path).expanduser()
        self.session_id = session_id
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="encore-journal")
        self._db = None  # used only by the writer
        self._closed = False
        self._failed = False

    def step(self, entry: dict) -> None:
        what = entry["what"]
        if what in ("in", "out"):
            msg = entry["msg"]
            if msg.get("kind") not in ("control_update", "control_ack") or msg.get("session_id") != self.session_id:
                return
            self._enqueue(entry["t_ms"], msg["kind"], entry)
        elif what in ("start", "open", "closed", "reconnect", "replay_required", "lost", "ending", "end_wait",
                      "end", "camera_codec", "audio_codec"):
            self._enqueue(entry["t_ms"], what, entry)

    def event(self, t_ms: int, cursor: int, event: dict) -> None:
        self._enqueue(t_ms, "event_update", event, cursor, event["event_id"], event["revision"], event["phase"])

    def _enqueue(self, t_ms, kind, payload, cursor=None, event_id=None, revision=None, phase=None):
        if not self._closed and not self._failed:
            row = (self.session_id, time.time_ns() // 1_000_000, t_ms, kind, cursor, event_id, revision, phase,
                   json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            self._writer.submit(self._insert, row)

    def _insert(self, row):
        if self._failed:
            return
        try:
            if self._db is None:
                self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                self._db = sqlite3.connect(self.path, isolation_level=None)
                self._db.execute("""
                    CREATE TABLE IF NOT EXISTS session_log (
                        id INTEGER PRIMARY KEY, session_id TEXT NOT NULL,
                        recorded_at_ms INTEGER NOT NULL, t_ms INTEGER NOT NULL, kind TEXT NOT NULL,
                        cursor INTEGER, event_id TEXT, revision INTEGER, phase TEXT,
                        payload TEXT NOT NULL, UNIQUE (session_id, event_id, revision))
                """)
            self._db.execute("""
                INSERT INTO session_log (session_id, recorded_at_ms, t_ms, kind, cursor, event_id, revision, phase, payload)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (session_id, event_id, revision) DO NOTHING
            """, row)
        except (OSError, sqlite3.Error) as exc:
            self._failed = True
            print(f"[encore] Cannot write session history to {self.path}: {exc}", file=sys.stderr)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._writer.submit(self._close_connection)
        self._writer.shutdown(wait=True)

    def _close_connection(self):
        if self._db is not None:
            self._db.close()
