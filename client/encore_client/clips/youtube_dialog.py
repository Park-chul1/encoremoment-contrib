"""Modeless upload of one saved clip, using the exact range shown in the player."""
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QProcess, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout)

from .youtube_upload import PRIVACY, UploadError, trim_arguments, video_metadata
from .youtube_config import find_config, import_config


class YouTubeDialog(QDialog):
    connected = Signal(object)

    def __init__(self, clip, path, credentials, parent):
        super().__init__(parent)
        self.setWindowTitle("Upload to YouTube")
        self.resize(440, 300)
        self.clip = clip
        self.trim_ms = clip.trim_ms
        self.source = path
        self.credentials = credentials
        self.config_path = find_config()
        self.choose_account = False
        self.worker = QProcess(self)
        self.worker.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        self.worker.started.connect(self._on_started)
        self.worker.readyReadStandardOutput.connect(self._read_worker)
        self.worker.finished.connect(self._worker_finished)
        self.worker.errorOccurred.connect(self._worker_error)
        self.encoder = QProcess(self)
        self.encoder.finished.connect(self._trim_finished)
        self.encoder.errorOccurred.connect(self._encoder_error)
        self.temporary = None
        self.job = None
        self.video_id = None
        self.closing = False
        self.title = QLineEdit((clip.title or path.stem)[:100])
        self.description = QPlainTextEdit()
        self.description.setMaximumHeight(85)
        self.privacy = QComboBox()
        for setting in PRIVACY:
            self.privacy.addItem(setting.capitalize(), setting)
        form = QFormLayout()
        form.addRow("Title", self.title)
        form.addRow("Description", self.description)
        form.addRow("Visibility", self.privacy)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.progress = QProgressBar()
        self.progress.hide()
        self.account = QPushButton("Choose Google account")
        self.account.clicked.connect(self._choose_account)
        self.import_button = QPushButton("Import app configuration…")
        self.import_button.clicked.connect(self._import_config)
        self.import_button.setVisible(self.config_path is None and not credentials)
        self.submit = QPushButton("Upload")
        self.submit.setDefault(False)
        self.submit.setAutoDefault(False)
        self.submit.clicked.connect(self._submit)
        self.open_video = QPushButton("Open on YouTube")
        self.open_video.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl(f"https://www.youtube.com/watch?v={self.video_id}")))
        self.open_video.hide()
        self.close_button = QPushButton("Cancel")
        self.close_button.clicked.connect(self.reject)
        actions = QHBoxLayout()
        for button in (self.account, self.submit, self.open_video, self.close_button):
            actions.addWidget(button)
            button.setAutoDefault(False)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addWidget(self.import_button)
        layout.addLayout(actions)
        self._connect()

    def _connect(self):
        self.error_message = None
        self.account.setEnabled(False)
        self.submit.setEnabled(False)
        self.status.setText("Connecting to YouTube…" if self.credentials else
                            "Connect your Google account in the browser, then return here.")
        self.worker.start(sys.executable, ["-m", "encore_client.clips.youtube_upload"])

    def _on_started(self):
        self._send({"config": str(self.config_path) if self.config_path else None,
                    "credentials": self.credentials, "choose_account": self.choose_account})

    def _send(self, data):
        self.worker.write((json.dumps(data) + "\n").encode())

    def _read_worker(self):
        while not self.closing and self.worker.canReadLine():
            try:
                message = json.loads(bytes(self.worker.readLine()))
            except (ValueError, UnicodeError):
                continue  # A browser launcher can also write to the child's standard output.
            if not isinstance(message, dict):
                continue
            if "connected" in message:
                self.import_button.hide()
                self.credentials = message["connected"]
                self.connected.emit(self.credentials)
                self.account.setEnabled(True)
                self.submit.setEnabled(True)
                self.status.setText("Connected to YouTube. Review the details and select Upload.")
            elif "progress" in message:
                self.progress.setValue(message["progress"])
            elif "video" in message:
                self.video_id = message["video"]
                self.progress.setValue(100)
                self.status.setText("Upload complete. YouTube may still be processing the video.")
                self.open_video.show()
                self.close_button.setText("Close")
            elif "error" in message:
                if self.job is None:
                    self.import_button.show()
                self._failed(message["error"])

    def _import_config(self):
        path, _ = QFileDialog.getOpenFileName(self, "Team Desktop app configuration", "", "JSON (*.json)")
        if path:
            try:
                self.config_path = import_config(Path(path))
            except (OSError, ValueError) as exc:
                self.status.setText(str(exc))
                return
            self._choose_account()

    def _choose_account(self):
        self._stop(self.worker)
        self.credentials = None
        self.choose_account = True
        self.connected.emit(None)
        self.job = None
        self._set_editable(True)
        self.progress.hide()
        self._connect()

    def _submit(self):
        try:
            title, description, privacy = (self.title.text(), self.description.toPlainText(),
                                           self.privacy.currentData())
            video_metadata(title, description, privacy)
            if not self.source.is_file() or not self.source.stat().st_size:
                raise UploadError("The saved clip file is missing or empty.")
            self.job = dict(title=title, description=description, privacy=privacy)
            if self.trim_ms:
                ffmpeg = shutil.which("ffmpeg")
                if not ffmpeg:
                    try:
                        from imageio_ffmpeg import get_ffmpeg_exe
                        ffmpeg = get_ffmpeg_exe()
                    except (ImportError, RuntimeError) as exc:
                        raise UploadError("The FFmpeg included with the desktop dependencies is unavailable.") from exc
                self.temporary = TemporaryDirectory(prefix="encore-youtube-")
                self.output = Path(self.temporary.name) / "highlight.webm"
                args = trim_arguments(self.source, self.trim_ms, self.output)
                self.status.setText("Preparing the previewed range…")
                self.encoder.start(ffmpeg, args)
            else:
                self._upload(self.source)
        except (OSError, UploadError) as exc:
            self._clear_temp()
            self.job = None
            self.status.setText(str(exc))
            return
        self._set_editable(False)
        self.submit.setEnabled(False)
        self.account.setEnabled(False)

    def _set_editable(self, enabled):
        for field in (self.title, self.description, self.privacy):
            field.setEnabled(enabled)

    def _trim_finished(self, code, _exit_status):
        if self.closing:
            return
        if code or not self.output.is_file() or not self.output.stat().st_size:
            self._failed("Could not prepare the playback range. Check the clip and the FFmpeg codecs.")
            self._clear_temp()
        else:
            self._upload(self.output)

    def _upload(self, file):
        self.status.setText("Uploading to YouTube…")
        self.progress.setValue(0)
        self.progress.show()
        self._send({**self.job, "path": str(file)})
        self.worker.closeWriteChannel()

    def _failed(self, message):
        self.error_message = message
        self.submit.setEnabled(False)
        self.account.setEnabled(True)
        self.status.setText(message)

    def _worker_finished(self, _code, _exit_status):
        if self.closing:
            return
        self._read_worker()
        if self.encoder.state() != QProcess.ProcessState.NotRunning:
            self._stop(self.encoder)
        self._clear_temp()
        if not self.error_message and not self.video_id:
            self._failed("YouTube connection ended. Check YouTube Studio before retrying an upload.")

    def _worker_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._failed("The YouTube upload worker could not start.")

    def _encoder_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self._clear_temp()
            self._failed("FFmpeg could not start.")

    def _stop(self, process):
        if process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(2000)

    def _clear_temp(self):
        if self.temporary:
            self.temporary.cleanup()
            self.temporary = None

    def done(self, result):
        self.closing = True
        self._stop(self.encoder)
        self._stop(self.worker)
        self._clear_temp()
        super().done(result)
