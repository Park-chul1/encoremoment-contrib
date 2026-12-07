"""The window's V1/V2 switch: one run, the next Start uses the version chosen.

V1 is the real session server over a WebSocket (with the loudness stand-in);
V2 is the in-app queue with the stand-in model loaded in place of the device
profile's. Offscreen Qt, driven through the app's own entry point and buttons.
"""
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from urllib.parse import urlsplit

import pytest

from encore_client.__main__ import SessionMaker, main
from encore_client.session.session import Conn
from encore_client.session.versions import V1, V2, DeviceLoader, ServerProbe, Versions, readyz_url
from encore_server.models import LoudnessModel
from encore_server.profiles import Profile
from live_harness import write_wav
from test_session_restart import ui_wait

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class Probe:
    """A ServerProbe that is told its answer."""
    def __init__(self, status=("ready", "")):
        self.status = status
        self.active = True

    def start(self):
        pass

    def set_active(self, on):
        self.active = on

    def stop(self):
        pass


def closed_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Runtime:
    url = "inproc://device"
    model_name = "stand-in"

    def __init__(self):
        self.stopped = False

    def stop(self):
        self.stopped = True


def test_versions_point_the_maker_at_the_chosen_runtime():
    maker = SessionMaker("ws://server", version=V1, camera_codec="webp", audio_codec="opus", webp_quality=87)
    release = Event()
    runtime = Runtime()

    def load():
        assert release.wait(5)
        return runtime

    probe = Probe(("waiting", ""))
    versions = Versions(maker, V1, server_url="ws://server", loader=DeviceLoader(load), probe=probe,
                        server_options={"camera_codec": "webp", "audio_codec": "opus"})
    assert versions.blocked() is None and not versions.stale
    assert (versions.label(V1), versions.label(V2)) == ("V1 · Checking…", "V2 · Loading…")
    probe.status = ("unavailable", "no answer from ws://server")
    assert versions.label(V1) == "V1 · Unavailable"
    assert versions.blocked() is None  # V1's session reaches the server itself at Start
    assert versions.warning() == "V1 is unavailable: no answer from ws://server."
    probe.status = ("ready", "")
    assert versions.label(V1) == "V1 · Server" and versions.warning() is None
    versions.select(V2)
    assert versions.stale and versions.blocked() == "Loading the on-device models…"
    with pytest.raises(RuntimeError):
        versions.use_selected()
    release.set()
    ui_wait(_NoApp, lambda: versions.loader.state == "ready")
    assert versions.blocked() is None and versions.label(V2) == "V2 · On-device"
    versions.use_selected()
    assert (maker.version, maker.url, maker.device) == (V2, "inproc://device", runtime)
    assert (maker.options["camera_codec"], maker.options["audio_codec"], maker.options["webp_quality"]) == \
        ("rgb", "pcm", 87)
    assert not versions.stale
    versions.select(V1)
    versions.use_selected()
    assert (maker.version, maker.url, maker.device) == (V1, "ws://server", None)
    assert (maker.options["camera_codec"], maker.options["audio_codec"]) == ("webp", "opus")
    versions.loader.stop()
    assert runtime.stopped
    with pytest.raises(ValueError):
        versions.select("v3")


def test_a_failed_v2_load_blocks_only_v2():
    def load():
        raise RuntimeError("model folder is missing yamnet-head")

    versions = Versions(SessionMaker("ws://server", version=V1), V2, server_url="ws://server",
                        loader=DeviceLoader(load), server_options={}, probe=Probe())
    ui_wait(_NoApp, lambda: versions.loader.state == "unavailable")
    assert versions.label(V2) == "V2 · Unavailable"
    assert versions.blocked() == "V2 is unavailable: model folder is missing yamnet-head"
    versions.select(V1)
    assert versions.blocked() is None


class _NoApp:
    """``ui_wait`` without a Qt application."""
    @staticmethod
    def processEvents():
        pass


def test_readyz_url():
    assert readyz_url("ws://127.0.0.1:8765") == "http://127.0.0.1:8765/readyz"
    assert readyz_url("wss://encore.example/") == "https://encore.example/readyz"


class NotReady(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(503)
        self.end_headers()
        self.wfile.write(b"Inference queue unavailable\n")

    def log_message(self, *args):
        pass


def test_the_probe_says_whether_the_server_answers(server):
    _app, port = server
    assert ServerProbe(f"ws://127.0.0.1:{port}").check() == ("ready", "")
    dead = f"ws://127.0.0.1:{closed_port()}"
    assert ServerProbe(dead).check() == ("unavailable", f"no answer from {dead}")
    busy = ThreadingHTTPServer(("127.0.0.1", 0), NotReady)
    Thread(target=busy.serve_forever, daemon=True).start()
    try:
        url = f"ws://127.0.0.1:{busy.server_address[1]}"
        assert ServerProbe(url).check() == (
            "unavailable", f"the server at {url} is not ready (Inference queue unavailable)")
    finally:
        busy.shutdown()
        busy.server_close()


def test_the_probe_notices_a_server_that_goes_away():
    from encore_server.server import EncoreServer, serve_in_thread

    url, stop = serve_in_thread(EncoreServer(LoudnessModel(), idle_s=0.3))
    probe = ServerProbe(f"ws://127.0.0.1:{urlsplit(url).port}", interval_s=0.05)
    probe.start()
    try:
        ui_wait(_NoApp, lambda: probe.status[0] == "ready")
        stop()
        ui_wait(_NoApp, lambda: probe.status[0] == "unavailable")
        assert probe.status[1].startswith("no answer from")
    finally:
        probe.stop()


@pytest.mark.parametrize("argv", [
    ["--profile", "v1", "--models", "m", "--headless", "--mic-wav", "x.wav"],
    ["--server", "ws://h:1", "--models", "m", "--demo"],
    ["--profile", "v1", "--models", "m", "--local-server", "yamnet"],
    ["--models", "m", "--no-player", "--mic"],
])
def test_the_switch_needs_a_live_window_run(argv):
    with pytest.raises(SystemExit):
        main(argv)


def run_window(app, monkeypatch, tmp_path, argv, drive, *, load=None):
    """``main(argv)`` in the window without a player; ``drive(workspace, mic)`` presses the buttons."""
    from PySide6.QtWidgets import QApplication, QMainWindow

    from encore_client.ui.workspace import Workspace

    loads = []

    def default_load(profile, folder, *, face_python):
        loads.append(profile.name)
        return LoudnessModel(), None

    monkeypatch.setattr(Profile, "load", load or default_load)
    wav = write_wav(tmp_path / "quiet.wav", [(1, 0)])

    def exec_(_app):
        win = next(w for w in app.topLevelWidgets() if isinstance(w, QMainWindow) and w.isVisible())
        workspace = win.findChild(Workspace)
        try:
            drive(workspace, workspace.session_users[0])
        finally:
            workspace.shutdown()
            win.close()
        return 0

    monkeypatch.setattr(QApplication, "exec", exec_)
    assert main(["--no-player", "--mic-wav", str(wav), "--clip-index", str(tmp_path / "index.json"),
                 "--event-db", str(tmp_path / "events.db"), "--models", str(tmp_path), *argv]) == 0
    return loads


def run_session(app, workspace, mic):
    """Start, let the WAV microphone send its two chunks, End; the session."""
    ui_wait(app, lambda: workspace.session_panel.start_btn.isEnabled())
    workspace.session_panel.start_btn.click()
    session = workspace.session
    ui_wait(app, lambda: mic.done and session.audio_sent == 2 and not session.media_pending)
    assert not any(b.isEnabled() for b in workspace.version_buttons.values())  # locked while it runs
    assert "End the session" in workspace.version_buttons[V1].toolTip()
    workspace.session_panel.end_btn.click()
    ui_wait(app, lambda: session.state is Conn.ENDED)
    workspace.refresh()
    return session


def test_switching_between_sessions_uses_the_other_runtime(app, server, tmp_path, monkeypatch):
    server_app, port = server
    seen = []

    def drive(workspace, mic):
        buttons = workspace.version_buttons
        ui_wait(app, lambda: [b.text() for b in buttons.values()] == ["V1 · Server", "V2 · On-device"])
        assert buttons[V1].isChecked()
        seen.append(run_session(app, workspace, mic))
        ui_wait(app, lambda: workspace.versions.loader.state == "ready" and buttons[V2].isEnabled())
        assert "on this computer" in buttons[V2].toolTip()
        buttons[V2].click()
        assert buttons[V2].isChecked() and not buttons[V1].isChecked()
        seen.append(run_session(app, workspace, mic))
        buttons[V1].click()
        seen.append(run_session(app, workspace, mic))

    loads = run_window(app, monkeypatch, tmp_path, ["--profile", "v1", "--server", f"ws://127.0.0.1:{port}"],
                       drive)
    assert loads == ["device"]  # once, in the background, kept for the next V2 session
    first, second, third = seen
    assert len({s.session_id for s in seen}) == 3
    assert first.url.startswith("ws://") and third.url.startswith("ws://")
    assert second.url.startswith("inproc://")
    assert (second.camera_codec, second.audio_codec) == ("rgb", "pcm")
    assert first.camera_codec == third.camera_codec == "webp"
    assert set(server_app.sessions) == {first.session_id, third.session_id}  # V2 never reached the server
    for session in seen:
        assert session.end_settled is True


def test_starting_on_v2_waits_for_its_models(app, server, tmp_path, monkeypatch):
    server_app, port = server
    release = Event()
    seen = []

    def slow_load(profile, folder, *, face_python):
        assert release.wait(5)
        return LoudnessModel(), None

    def drive(workspace, mic):
        assert workspace.version_buttons[V2].isChecked()
        assert workspace.version_buttons[V2].text() == "V2 · Loading…"
        start = workspace.session_panel.start_btn
        ui_wait(app, lambda: not start.isEnabled())
        assert workspace.start_caption.text() == "Loading the on-device models…"
        workspace.start_session()  # pressed anyway: nothing starts
        assert workspace.session.state is Conn.IDLE
        release.set()
        seen.append(run_session(app, workspace, mic))

    run_window(app, monkeypatch, tmp_path, ["--profile", "v2", "--server", f"ws://127.0.0.1:{port}"], drive,
               load=slow_load)
    (session,) = seen
    assert session.url.startswith("inproc://") and not server_app.sessions


def test_a_v2_that_cannot_load_leaves_v1(app, server, tmp_path, monkeypatch):
    server_app, port = server
    seen = []

    def broken(profile, folder, *, face_python):
        raise OSError("yamnet-head: no such folder")

    def drive(workspace, mic):
        buttons = workspace.version_buttons
        ui_wait(app, lambda: not buttons[V2].isEnabled())
        assert buttons[V2].text() == "V2 · Unavailable"
        assert "yamnet-head: no such folder" in buttons[V2].toolTip()
        ui_wait(app, lambda: not workspace.session_panel.start_btn.isEnabled())  # the panel's own tick
        assert workspace.start_caption.text().startswith("V2 is unavailable")
        buttons[V1].click()
        seen.append(run_session(app, workspace, mic))

    run_window(app, monkeypatch, tmp_path, ["--local-server", "device", "--server", f"ws://127.0.0.1:{port}"],
               drive, load=broken)
    (session,) = seen
    assert session.url.startswith("ws://") and set(server_app.sessions) == {session.session_id}


def test_an_unreachable_server_is_labelled_and_v2_still_runs(app, tmp_path, monkeypatch):
    dead = f"ws://127.0.0.1:{closed_port()}"
    seen = []

    def drive(workspace, mic):
        buttons = workspace.version_buttons
        ui_wait(app, lambda: buttons[V1].text() == "V1 · Unavailable")
        assert buttons[V1].isEnabled()  # it may come back: still choosable
        assert buttons[V1].toolTip() == f"V1 is unavailable: no answer from {dead}."
        assert workspace.start_caption.text() == f"V1 is unavailable: no answer from {dead}."
        ui_wait(app, lambda: buttons[V2].text() == "V2 · On-device")
        buttons[V2].click()
        seen.append(run_session(app, workspace, mic))

    run_window(app, monkeypatch, tmp_path, ["--profile", "v1", "--server", dead], drive)
    (session,) = seen
    assert session.url.startswith("inproc://")
