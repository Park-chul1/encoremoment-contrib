"""WebSocket front end of the session server.

Serves ``/v1/sessions/<session_id>/stream`` (contracts/README.md): text
frames are PC messages, binary frames are audio. On connect the PC first gets
every committed result after ``?after=<cursor>`` (default 0), so a PC that
reconnects catches up (R11). A normal close (code 1000, the PC's End) ends
the session; a dropped connection leaves it open for a reconnect for
``lease_s`` seconds. If the PC is not back by then (it pressed End while
offline, or it is gone), the server ends the session as End would, so open
reactions get their FINAL, and forgets it: a later connection starts a new
session, which the PC reports as lost.

The live session and replay cursor are process-local. When history is enabled,
FINAL metadata is archived in PostgreSQL and available through the history route.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from contextlib import aclosing
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from websockets.asyncio.server import serve, unix_serve
from websockets.exceptions import ConnectionClosed

from .contract import opus_available
from .detector import DetectorConfig, Frame
from .history import HistoryUnavailable, OutboxUnavailable, PostgresHistory, SessionArchive
from .session import IDLE_S, ServerSession
from .score_queue import InferenceUnavailable
from .stream import messages_with_idle

PATH = re.compile(r"^/v1/sessions/([A-Za-z0-9_-]{4,64})/stream$")
HISTORY_PATH = re.compile(r"^/v1/sessions/([A-Za-z0-9_-]{4,64})/events$")
POLL_S = 0.5
MAX_MESSAGE = 1 << 20
LEASE_S = 60.0  # a dropped session waits this long; the PC retries every 10 s at most


class EncoreServer:
    def __init__(
        self,
        model: Callable[[bytes], dict[str, float]],
        config: DetectorConfig | None = None,
        *,
        history: PostgresHistory | None = None,
        face_model=None,
        rules=None,
        say: Callable[[str], None] = lambda line: None,
        idle_s: float = IDLE_S,
        lease_s: float = LEASE_S,
        on_frame: Callable[[str, Frame], None] | None = None,
    ) -> None:
        """``on_frame(session_id, frame)``: every analysed frame, for debugging tools.
        It is called on a worker thread."""
        self.archive = SessionArchive(history, say) if history is not None else None
        self.face_model = face_model
        self.rules = rules  # reaction -> TabRules, for ServerSession
        self.model = model
        self.config = config or DetectorConfig()
        self.say = say
        self.idle_s = idle_s
        self.lease_s = lease_s
        self.on_frame = on_frame
        self.sessions: dict[str, ServerSession] = {}
        self._active: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._leases: dict[str, asyncio.Task] = {}  # dropped sessions waiting for their PC

    async def run(self, host: str, port: int, *, unix_socket: str | None = None) -> None:
        options = dict(process_request=self.check_path, process_response=self.advertise_codecs, max_size=MAX_MESSAGE)
        if unix_socket:
            listener = unix_serve(self.handler, unix_socket, **options)
            address = unix_socket
        else:
            listener = serve(self.handler, host, port, **options)
            address = f"ws://{host}:{port}/v1/sessions/<session_id>/stream"
        try:
            async with listener:
                if self.archive:
                    self.archive.start()
                self.say(f"listening on {address}")
                await asyncio.get_running_loop().create_future()  # until cancelled
        finally:
            await self.finish_history()

    async def finish_history(self) -> None:
        """After all WS handlers exit, finalize and drain known sessions on orderly stop."""
        for lease in self._leases.values():
            lease.cancel()  # the sessions they wait for are finalized here
        self._leases.clear()
        if self.archive is None:
            return
        stage_failure = None
        # First preserve every open session. A slow SQL write must never delay another
        # session's finalization past the service manager's termination deadline.
        for session in self.sessions.values():
            for msg in session.end():
                self._report(session.session_id, msg)
            try:
                await self.archive.stage(session)
            except OutboxUnavailable as exc:
                stage_failure = exc
                self.say(f"{session.session_id}: local outbox unavailable during shutdown; check disk immediately")
        try:
            async with asyncio.timeout(5):
                await self.archive.stop()
                for sid in await asyncio.to_thread(self.archive.outbox.sessions):
                    await self.archive.drain(sid)
        except (TimeoutError, HistoryUnavailable):
            self.say("FINALs pending in the durable history outbox will be retried on restart")
        if stage_failure is not None:
            raise stage_failure

    async def check_path(self, connection, request):
        path = urlsplit(request.path).path
        if path in ("/readyz", "/livez"):
            for what, worker in (("Face", self.face_model), ("Sound", self.model)):
                if not getattr(worker, "ready", True):
                    return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, f"{what} worker unavailable\n")
            if path == "/readyz":
                probes = (getattr(model, "available", None) for model in (self.model, self.face_model))
                checks = await asyncio.gather(*(asyncio.to_thread(probe) for probe in probes if callable(probe)))
                if not all(checks):
                    return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "Inference queue unavailable\n")
            if path == "/readyz" and self.archive is not None:
                try:
                    await self.archive.check()
                except HistoryUnavailable:
                    return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "History unavailable\n")
            return connection.respond(HTTPStatus.OK, "OK\n")
        history_route = HISTORY_PATH.fullmatch(path)
        if self.archive is not None and history_route:
            sid = history_route.group(1)
            try:
                if sid in self.sessions:
                    await self.archive.flush(self.sessions[sid])
                else:
                    await self.archive.drain(sid)
                events = await self.archive.store.for_session(sid)
            except HistoryUnavailable:
                return connection.respond(HTTPStatus.SERVICE_UNAVAILABLE, "History temporarily unavailable\n")
            response = connection.respond(HTTPStatus.OK, json.dumps({"session_id": sid, "events": events}))
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "application/json"
            response.headers["Cache-Control"] = "no-store"
            return response
        if PATH.match(path) is None:
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found: use /v1/sessions/<session_id>/stream\n")
        return None

    def advertise_codecs(self, connection, request, response):
        if response.status_code == 101 and opus_available():
            response.headers["X-Encore-Audio-Opus"] = "1"
        if response.status_code == 101 and self.face_model is not None:
            try:
                from PIL import features
            except ImportError:
                return response
            if features.check("webp"):
                response.headers["X-Encore-Face-WebP"] = "1"
            if features.check_codec("jpg"):
                response.headers["X-Encore-Face-Codec"] = "jpeg"
        return response

    async def handler(self, ws) -> None:
        url = urlsplit(ws.request.path)
        sid = PATH.match(url.path).group(1)
        try:
            after = int(parse_qs(url.query).get("after", ["0"])[0])
        except ValueError:
            after = 0
        lease = self._leases.pop(sid, None)
        if lease is not None:
            lease.cancel()  # its PC is back in time
        session = self.sessions.get(sid)
        if session is None:
            watch = (lambda frame, sid=sid: self.on_frame(sid, frame)) if self.on_frame else None
            session = self.sessions[sid] = ServerSession(sid, self.model, self.config, idle_s=self.idle_s,
                                                         on_frame=watch, face_model=self.face_model,
                                                         event_prefix=f"evt-{uuid4().hex}" if self.archive else "evt",
                                                         rules=self.rules)
            self._locks[sid] = asyncio.Lock()
        windows = 0
        lock = self._locks[sid]
        old = self._active.get(sid)
        self._active[sid] = ws
        if old is not None:
            await old.close(1000, "replaced by a new connection")
        self.say(f"{sid}: connected, {len(session.results_after(after))} result(s) to replay")
        try:
            async with lock:
                if self.archive:
                    await self.archive.notify(session)
                replay = session.results_after(after)
            for msg in replay:
                await ws.send(json.dumps(msg, ensure_ascii=False))
            async with aclosing(messages_with_idle(ws.recv, POLL_S)) as messages:
                async for data in messages:
                    async with lock:
                        if data is None:
                            out = session.on_idle()
                        elif isinstance(data, bytes):
                            stale = session.stale_chunks
                            out = await asyncio.to_thread(session.on_audio, data)
                            if session.stale_chunks > stale and session.stale_chunks % 20 == 1:
                                self.say(f"{sid}: analysis fell behind; {session.stale_chunks} stale chunk(s) "
                                         "skipped so far")
                        else:
                            out = session.on_text(data)
                        if self.archive:
                            await self.archive.notify(session)
                    for msg in out:
                        if msg["kind"] == "demo_scores":
                            windows += 1
                            if windows == 1 or windows % 10 == 0:
                                self.say(f"{sid}: window {windows} laughter={msg['laughter']:.3f} "
                                         f"faces {msg['faces']} seen={msg['faces_seen']}/{msg['face_frames']}")
                        self._report(sid, msg)
                        await ws.send(json.dumps(msg, ensure_ascii=False))
        except InferenceUnavailable as exc:
            self.say(f"{sid}: {exc}; closing stream at missing inference window")
            try:
                async with lock:
                    session.end()
                    if self.archive:
                        await self.archive.notify(session)
            finally:
                await ws.close(1013, "inference temporarily unavailable")
        except OutboxUnavailable:
            self.say(f"{sid}: local history outbox unavailable; closing stream before delivering FINAL")
            await ws.close(1011, "local history outbox unavailable")
        except ConnectionClosed:
            pass
        finally:
            if self._active.get(sid) is ws:
                del self._active[sid]
                if ws.close_code == 1000:
                    async with lock:
                        final = session.end()
                        for msg in final:
                            self._report(sid, msg)
                        if self.archive:
                            await self.archive.notify(session)
                    self.say(f"{sid}: session ended")
                else:
                    self.say(f"{sid}: connection dropped ({ws.close_code}); kept {self.lease_s:g} s for a reconnect")
                    self._leases[sid] = asyncio.create_task(self._expire(sid, session))

    async def _expire(self, sid: str, session: ServerSession) -> None:
        """End a dropped session whose PC did not reconnect within the lease (R11)."""
        await asyncio.sleep(self.lease_s)
        if self._leases.get(sid) is not asyncio.current_task():
            return
        del self._leases[sid]
        if sid in self._active or self.sessions.get(sid) is not session:
            return
        # Forget it before anything awaits, so a connection from now on starts a new session.
        del self.sessions[sid]
        lock = self._locks.pop(sid)
        try:
            async with lock:
                for msg in session.end():
                    self._report(sid, msg)
                if self.archive:
                    await self.archive.notify(session)
                    self.archive.forget(sid)
        except OutboxUnavailable:
            self.say(f"{sid}: local history outbox unavailable; the expired session's FINALs were not archived")
            return
        self.say(f"{sid}: no reconnect within {self.lease_s:g} s; session ended")

    def _report(self, sid: str, msg: dict[str, Any]) -> None:
        if msg["kind"] == "control_ack":
            self.say(f"{sid}: {msg['sensor']} generation {msg['generation']} {msg['status']}"
                     + (f" ({msg['reason']})" if "reason" in msg else ""))
        elif msg["kind"] == "event_update":
            ev = msg["event"]
            pb = ev["playback"]
            where = f" at {pb['timecode_start_ms'] / 1000:.1f} s of {pb['title']!r}" if pb["status"] == "mapped" else ""
            self.say(f"{sid}: #{msg['cursor']} {ev['event_id']} {ev['reaction']['type']} {ev['phase']} "
                     f"confidence {ev['reaction']['confidence']:.2f} intensity {ev['intensity']['combined']:.2f}{where}")


def serve_in_thread(app: EncoreServer, host: str = "127.0.0.1", port: int = 0):
    """Run ``app`` on a background thread (tests, demos). Returns (ws URL, stop function)."""
    loop = asyncio.new_event_loop()
    started = threading.Event()
    box: dict[str, Any] = {}

    async def main() -> None:
        async with serve(app.handler, host, port, process_request=app.check_path,
                         process_response=app.advertise_codecs, max_size=MAX_MESSAGE) as server:
            if app.archive:
                app.archive.start()
            box["server"] = server
            box["port"] = server.sockets[0].getsockname()[1]
            started.set()
            await server.wait_closed()
        await app.finish_history()

    thread = threading.Thread(target=loop.run_until_complete, args=(main(),), name="encore-server", daemon=True)
    thread.start()
    if not started.wait(5):
        raise RuntimeError("server did not start")

    def stop() -> None:
        loop.call_soon_threadsafe(box["server"].close)
        thread.join(5)

    return f"ws://{host}:{box['port']}", stop
