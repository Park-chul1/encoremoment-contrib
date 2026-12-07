import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from encore_client.clips.panel import ClipPanel
from encore_client.clips import youtube_config
from encore_client.clips.youtube_upload import UploadError, transfer_chunks, trim_arguments, video_metadata

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "samples/clips/clip_001_ready.mp4"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def wait_for(app, condition):
    deadline = time.monotonic() + 10
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    assert condition()


@pytest.mark.parametrize("fields", [("", "", "private"), ("x" * 101, "", "private"),
                                    ("a", "한" * 1667, "private"), ("a", "", "unknown")])
def test_invalid_metadata(fields):
    with pytest.raises(UploadError):
        video_metadata(*fields)


@pytest.mark.parametrize("trim", [(1000,), (3000, 2000), (-1, 1000), (1000, 1000)])
def test_invalid_range_never_falls_back_to_whole_file(trim):
    with pytest.raises(UploadError):
        trim_arguments(SOURCE, trim, "unused.webm")


def test_interruption_retries_the_same_transfer(monkeypatch):
    status = Mock()
    status.progress.return_value = 0.5
    send = Mock(side_effect=[(status, None), ConnectionResetError(), (None, {"id": "test_id"})])
    delays, progress = [], []
    monkeypatch.setattr(time, "sleep", delays.append)
    assert transfer_chunks(send, progress.append) == "test_id"
    assert progress == [50] and delays == [1] and send.call_count == 3


def test_unconfirmed_upload_stops_after_bounded_retries(monkeypatch):
    send = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises(UploadError, match="Check YouTube Studio"):
        transfer_chunks(send, lambda _: None)
    assert send.call_count == 6


def test_video_only_trim_starts_at_preview_frame(tmp_path):
    source = tmp_path / "padded.webm"
    output = tmp_path / "highlight.webm"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=red:s=32x32:r=10:d=1", "-f", "lavfi", "-i", "color=blue:s=32x32:r=10:d=1",
                    "-filter_complex", "concat=n=2:v=1:a=0", "-c:v", "libvpx-vp9", "-g", "100",
                    str(source)], check=True)
    subprocess.run(["ffmpeg", *trim_arguments(source, (1100, 1500), output)], check=True)
    frames = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output), "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "-"])
    assert len(frames) == 4 * 32 * 32 * 3
    assert max(frames[0::3]) < 20 and min(frames[2::3]) > 230


@pytest.mark.parametrize("trim", [[], [1100, 2300]])
def test_saved_clips_upload_confirmation_and_result(app, tmp_path, monkeypatch, trim):
    # Exercise the actual dialog, pipes, media preparation and cleanup with a local
    # stand-in at the Google boundary. No Google account or network is involved.
    recording = tmp_path / "received.json"
    preview = tmp_path / "received.webm"
    worker = tmp_path / "receiver.py"
    worker.write_text(
        "import json, shutil, sys\n"
        "initial = json.loads(input())\n"
        "print(json.dumps({'connected': {'token': 'test'}}), flush=True)\n"
        "job = json.loads(input())\n"
        "with open(sys.argv[1], 'w') as f: json.dump(job, f)\n"
        "shutil.copyfile(job['path'], sys.argv[2])\n"
        "print(json.dumps({'progress': 60}), flush=True)\n"
        "print(json.dumps({'video': 'test_id'}), flush=True)\n")
    start = QProcess.start

    def start_process(process, program, arguments):
        if arguments == ["-m", "encore_client.clips.youtube_upload"]:
            return start(process, sys.executable, [str(worker), str(recording), str(preview)])
        return start(process, program, arguments)

    monkeypatch.setattr(QProcess, "start", start_process)
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"clips": [
        dict(clip_id="1", event_type="laugh", timecode="0", intensity=1, status="ready",
             title="우리 클립", path=SOURCE.name, trim_ms=trim),
        dict(clip_id="2", event_type="laugh", timecode="1", intensity=0, status="pending")]}))
    shutil.copyfile(SOURCE, tmp_path / SOURCE.name)
    panel = ClipPanel(index)
    panel.show()
    try:
        panel.list.setCurrentRow(1)
        assert not panel.upload_button.isEnabled()
        panel.list.setCurrentRow(0)
        panel.upload_button.click()
        dialog = panel.upload_dialog
        wait_for(app, dialog.submit.isEnabled)
        assert dialog.title.text() == "우리 클립" and dialog.privacy.currentData() == "private"
        assert not recording.exists() and not panel.upload_button.isEnabled()
        dialog.description.setPlainText("테스트")
        dialog.privacy.setCurrentIndex(dialog.privacy.findData("unlisted"))
        dialog.submit.click()
        wait_for(app, lambda: dialog.open_video.isVisible() and dialog.temporary is None)
        assert dialog.video_id == "test_id" and dialog.progress.value() == 100
        job = json.loads(recording.read_text())
        assert (job["title"], job["description"], job["privacy"]) == ("우리 클립", "테스트", "unlisted")
        if trim:
            assert not Path(job["path"]).exists()
            info = subprocess.check_output(["ffprobe", "-v", "error", "-show_format",
                                            "-show_streams", "-of", "json", str(preview)])
            info = json.loads(info)
            assert abs(float(info["format"]["duration"]) - 1.2) < 0.12
            assert {s["codec_type"] for s in info["streams"]} == {"audio", "video"}
        else:
            assert preview.read_bytes() == SOURCE.read_bytes()
    finally:
        if panel.upload_dialog:
            panel.upload_dialog.reject()
        panel.close()
    assert panel.upload_dialog is None and panel.upload_button.isEnabled()


def test_missing_config_allows_cancel_and_retry(app, monkeypatch):
    monkeypatch.setattr("encore_client.clips.youtube_dialog.find_config", lambda: None)
    panel = ClipPanel(ROOT / "samples/clip_index.json")
    panel.list.setCurrentRow(next(i for i, clip in enumerate(panel.clips) if clip.path == "clips/clip_001_ready.mp4"))
    panel.upload_selected()
    dialog = panel.upload_dialog
    try:
        wait_for(app, lambda: "Import the team's" in dialog.status.text())
        assert not dialog.submit.isEnabled() and dialog.import_button.isVisible()
    finally:
        dialog.reject()
        panel.close()


def test_imported_and_bundled_config_discovery(tmp_path, monkeypatch):
    bundled, imported = tmp_path / "bundled.json", tmp_path / "user/config.json"
    monkeypatch.delenv("ENCORE_YOUTUBE_CLIENT_CONFIG", raising=False)
    monkeypatch.setattr(youtube_config, "BUNDLED_CONFIG", bundled)
    monkeypatch.setattr(youtube_config, "user_config", lambda: imported)
    bundled.write_text(json.dumps({"installed": {"client_id": "test.apps.googleusercontent.com",
                                                "client_secret": "dummy", "refresh_token": "ignored"}}))
    assert youtube_config.find_config() == bundled
    assert youtube_config.import_config(bundled) == imported
    assert youtube_config.find_config() == imported
    monkeypatch.setenv("ENCORE_YOUTUBE_CLIENT_CONFIG", str(bundled))
    assert youtube_config.find_config() == bundled
    assert "refresh_token" not in imported.read_text()
    bundled.write_text('{"type":"service_account"}')
    with pytest.raises(ValueError):
        youtube_config.import_config(bundled)
    assert "test.apps.googleusercontent.com" in imported.read_text()


def test_release_archive_contains_only_desktop_registration(tmp_path):
    repo = tmp_path / "source"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "README.md").write_text("Encore Moment")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "commit", "-qm", "fixture"], cwd=repo, check=True)
    config = {"installed": {"client_id": "demo.apps.googleusercontent.com", "client_secret": "dummy"},
              "access_token": "user-token"}
    build = runpy.run_path(str(ROOT / "scripts/package-youtube-desktop.py"))["build_archive"]
    archive = tmp_path / "release.zip"
    build(repo, config, archive)
    with ZipFile(archive) as z:
        assert z.read("encore-moment/README.md") == b"Encore Moment"
        raw = z.read("encore-moment/client/encore_client/youtube-desktop.json")
        assert b"user-token" not in raw
        assert json.loads(raw) == youtube_config.desktop_registration(config)


def test_google_client_recovers_lost_final_response(tmp_path, monkeypatch):
    """Use Google's real media client with an in-memory HTTP transport."""
    pytest.importorskip("googleapiclient")
    import httplib2
    from encore_client.clips.youtube_upload import send_video

    data = b"v" * (1024 * 1024 + 31)
    path = tmp_path / "clip.webm"
    path.write_bytes(data)
    calls = []
    session = "https://www.googleapis.com/upload/test-session"

    def request(_self, uri, method="GET", body=None, headers=None, **kwargs):
        headers = {k.lower(): v for k, v in headers.items()}
        calls.append((method, headers.get("content-range")))
        if method == "POST":
            assert json.loads(body)["status"] == {"privacyStatus": "private"}
            return httplib2.Response({"status": "200", "location": session}), b""
        assert uri == session
        if len(calls) == 2:
            assert body.read() == data[:1024 * 1024]
            return httplib2.Response({"status": "308", "range": "bytes=0-1048575"}), b""
        if len(calls) == 3:
            assert body.read() == data[1024 * 1024:]
            raise ConnectionResetError("acknowledgement lost")
        return httplib2.Response({"status": "201"}), b'{"id":"abc123"}'

    monkeypatch.setattr(httplib2.Http, "request", request)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    credentials = dict(token="test", refresh_token="test", client_id="test", client_secret="test",
                       expiry="2099-01-01T00:00:00Z")
    progress = []
    assert send_video(credentials, path, video_metadata("A", "", "private"), progress.append) == "abc123"
    assert calls == [("POST", None), ("PUT", f"bytes 0-1048575/{len(data)}"),
                     ("PUT", f"bytes 1048576-{len(data)-1}/{len(data)}"), ("PUT", f"bytes */{len(data)}")]
    assert progress == [99]
