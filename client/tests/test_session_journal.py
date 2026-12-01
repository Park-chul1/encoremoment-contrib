"""The persistent client log records accepted revisions, independent of its full delivery trace."""
from contextlib import closing
import json
import sqlite3

from encore_client import __main__ as desktop
from encore_client.session.journal import SessionJournal


def test_desktop_persists_ordered_events_and_keeps_json_lines(tmp_path, monkeypatch):
    archive = tmp_path / "state" / "sessions.sqlite3"
    trace = tmp_path / "delivery.jsonl"
    monkeypatch.setattr(desktop, "default_event_db", lambda: archive)
    # This fixture reorders updates, replays delivered revisions and sends another session's event.
    options = ["--headless", "--demo", "--log", str(trace), "--timeout", "5"]
    assert desktop.main(options) == 0
    # A later launch with the same session ID can replay the whole event.
    assert desktop.main([*options, "--event-db", str(archive)]) == 0
    with closing(sqlite3.connect(archive)) as db:
        events = db.execute(
            "SELECT session_id, event_id, cursor, phase, revision FROM session_log WHERE kind='event_update' ORDER BY id"
        ).fetchall()
        assert events == [("ses-sample-04", "evt-0004", n, phase, n)
                          for n, phase in enumerate(("OPEN", "UPDATE", "FINAL"), start=1)]
        kinds = dict(db.execute("SELECT kind, count(*) FROM session_log GROUP BY kind"))
        assert kinds["start"] == kinds["end"] == 2
        assert kinds["control_update"] and kinds["control_ack"]
    trace_events = [entry for line in trace.read_text().splitlines() if (entry := json.loads(line))["what"] == "in"
                    and entry["msg"]["kind"] == "event_update"]
    assert len(trace_events) == 14


def test_journal_excludes_high_frequency_media_and_keeps_only_session_metadata(tmp_path):
    archive = tmp_path / "sessions.sqlite3"
    for sid in ("session-one", "session-two"):
        log = SessionJournal(archive, sid)
        log.step(dict(what="start", t_ms=10, session_id=sid))
        log.step(dict(what="out", t_ms=11, msg={"kind": "audio_chunk", "session_id": sid}, media_bytes=100))
        log.step(dict(what="in", t_ms=12, msg={"kind": "demo_scores", "session_id": sid}))
        log.step(dict(what="in", t_ms=13, msg={"kind": "control_ack", "session_id": "unrelated"}))
        log.step(dict(what="reconnect", t_ms=14, attempt=1, after=0))
        log.step(dict(what="end", t_ms=15, unsent=0))
        log.close()
        log.close()
    with closing(sqlite3.connect(archive)) as db:
        assert db.execute("SELECT session_id, kind FROM session_log ORDER BY id").fetchall() == [
            (sid, kind) for sid in ("session-one", "session-two") for kind in ("start", "reconnect", "end")
        ]
