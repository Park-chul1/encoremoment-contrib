"""The on-device desktop entry point and its bounded inference queue."""
import json
import socket
import time
import wave
from threading import Event

import pytest

from encore_client.__main__ import SessionMaker, main
from encore_client.clock import monotonic_ms
from encore_client.session import session as client
from encore_client.session.device import DeviceRuntime, DeviceTransport
from encore_server.models import LoudnessModel
from encore_server.profiles import Profile


def forbid(*args, **kwargs):
    pytest.fail("V2 used the wire transport")


@pytest.mark.parametrize("option", [("--profile", "v2"), ("--local-server", "device")])
def test_desktop_uses_direct_queue_through_end_and_restart(tmp_path, monkeypatch, option):
    monkeypatch.setattr(socket.socket, "connect", forbid)
    monkeypatch.setattr(socket.socket, "bind", forbid)
    monkeypatch.setattr(client, "encode_audio_frame", forbid)
    loads = []

    def load(profile, folder, *, face_python):
        loads.append(profile.name)
        return LoudnessModel(), None

    monkeypatch.setattr(Profile, "load", load)
    wav, trace = tmp_path / "input.wav", tmp_path / "trace.jsonl"
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(bytes(16000))
    assert main([*option, "--models", str(tmp_path), "--headless", "--no-player", "--sessions", "2",
                 "--mic-wav", str(wav), "--log", str(trace), "--event-db", str(tmp_path / "events.db"),
                 "--timeout", "0.3"]) == 0
    log = [json.loads(line) for line in trace.read_text().splitlines()]
    assert loads == ["device"]
    starts = [row for row in log if row["what"] == "start"]
    assert len({row["session_id"] for row in starts}) == 2
    assert all(row["url"].startswith("inproc://") for row in starts)
    media = [row for row in log if "wire_bytes" in row]
    assert len(media) == 2 and all(row["wire_bytes"] == 0 for row in media)
    assert all(row["media_bytes"] == 16000 for row in media)
    assert len([row for row in log if row["what"] == "end_wait" and row["settled"]]) == 2


class SlowDetector:
    def __init__(self):
        self.entered, self.release, self.idle, self.ended = (Event() for _ in range(4))
        self.calls = []

    def on_samples(self, header, pcm, image):
        self.entered.set()
        assert self.release.wait(5)
        self.calls.append(header["chunk"])
        return []

    def on_message(self, message):
        self.calls.append(message["kind"])
        return [message]

    def on_idle(self):
        self.idle.set()
        return []

    def end(self, *, wait_for_face):
        assert wait_for_face
        self.ended.set()


@pytest.mark.parametrize("disabled,expected,dropped", [
    (None, [0, "playback_anchor", 2, 3], 1),
    ("camera", [0, "playback_anchor", 3, "control_update"], 2),
    ("microphone", [0, "playback_anchor", "control_update"], 3),
])
def test_queue_bounds_media_and_preserves_control_order(disabled, expected, dropped):
    """Hold chunk 0 in inference so the other three arrive in a deterministic order."""
    detector = SlowDetector()
    link = DeviceTransport(detector)
    link.start()
    try:
        pcm, image = bytes(2), (1, 100, b"rgb")
        assert link.send_samples({"chunk": 0}, pcm, None)
        assert detector.entered.wait(5)
        assert link.send_samples({"chunk": 1}, pcm, None)
        assert link.send_control({"kind": "playback_anchor"})
        assert link.send_samples({"chunk": 2}, pcm, image)
        assert link.send_samples({"chunk": 3}, pcm, None)
        if disabled:
            assert link.send_control({"kind": "control_update", "sensor": disabled, "enabled": False})
        assert link.media_pending
        detector.release.set()
        assert detector.idle.wait(5)
        assert detector.calls == expected and not link.media_pending
        assert link.take_dropped() == dropped and link.take_dropped() == 0
        assert [p["kind"] for k, p in link.poll() if k == "message"] == [v for v in expected if isinstance(v, str)]
    finally:
        detector.release.set()
        link.close()
        link.thread.join(5)
    assert detector.ended.is_set()
    assert not link.send_samples({"chunk": 4}, pcm, None)

def test_raw_camera_receipt_and_fatal_model_error(monkeypatch, tmp_path):
    class Sound:
        name = "sound"
        sha256 = "0" * 64

        def __call__(self, pcm):
            if self.fail:
                raise RuntimeError("device lost")
            return {"laughter": .98}

    class Face:
        name = "face"
        sha256 = "0" * 64

        def __call__(self, image):
            assert image is rgb
            face_seen.set()
            return {"laugh": .9}

    def poll_until(condition):
        deadline = time.monotonic() + 5
        while not condition():
            assert time.monotonic() < deadline, session.reason
            session.poll()
            time.sleep(.005)

    rgb = bytes(320 * 180 * 3)
    face_seen = Event()
    sound = Sound()
    sound.fail = False
    monkeypatch.setattr(Profile, "load", lambda *args, **kwargs: (sound, Face()))
    monkeypatch.setattr(client, "encode_audio_frame", forbid)
    runtime = DeviceRuntime(tmp_path, None)
    session = SessionMaker(runtime.url, device=runtime, mic_clock=True)()
    try:
        session.start()
        poll_until(lambda: session.state is client.Conn.CONNECTED)
        sensor = session.set_sensor("camera", True)
        session.monitor_frames = True
        session.camera_frame = lambda start, end: (sensor["generation"], start, rgb)
        cap = monotonic_ms() + 1
        for n in range(5):
            assert session.send_audio(bytes(16_000), cap + n * 500)
            poll_until(lambda: not session.media_pending)
        poll_until(lambda: session.confirmed_image is not None)
        assert face_seen.is_set() and session.confirmed_image[2] is rgb
        sound.fail = True
        assert session.send_audio(bytes(16_000), cap + 2500)
        poll_until(lambda: session.state is client.Conn.DISCONNECTED)
        assert "device lost" in session.reason and session.retry_at_ms is None and session.lost
        assert session.audio_dropped == 1
    finally:
        session.end()
        runtime.stop()
