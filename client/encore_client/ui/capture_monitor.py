"""Local source frames and the detector's confirmation of receipt."""
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ..clock import monotonic_ms
from ..session.session import Conn


class FrameView(QWidget):
    def __init__(self, name):
        super().__init__()
        self.setAccessibleName(name)
        self.setMinimumSize(120, 105)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.key = None
        self.image = QImage()
        self.placeholder = ""

    def display(self, frame, placeholder=""):
        key = frame[:2] if frame is not None else None
        if self.key == key and self.placeholder == placeholder:
            return
        self.key, self.placeholder = key, placeholder
        self.image = (QImage(frame[2], 320, 180, 960, QImage.Format.Format_RGB888).copy()
                      if frame is not None else QImage())
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#15211f"))
        if self.image.isNull():
            painter.setPen(QColor("#c2d2cb"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
        else:
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(self.rect().center())
            painter.drawImage(target, self.image)
        painter.end()


class CaptureMonitor(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        views = QHBoxLayout()
        layout.addLayout(views)
        self.local = FrameView("Live webcam")
        self.received = FrameView("Detector-confirmed source frame")
        for view in (self.local, self.received):
            column = QVBoxLayout()
            column.addWidget(QLabel(view.accessibleName()))
            column.addWidget(view)
            views.addLayout(column)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def refresh(self, recorder, session):
        camera_on = session.view.sensors["camera"].enabled
        frame = recorder.latest_face() if camera_on else None
        self.local.display(frame, "Waiting for camera" if camera_on else "Camera off")
        confirmed = session.confirmed_image
        self.received.display(confirmed, "No receipt yet")
        if not camera_on:
            status = "Turn on the camera to see its frames."
        elif session.state is not Conn.CONNECTED:
            status = "Waiting for a connection to the detector."
        elif not session.view.sensors["microphone"].enabled:
            status = "Turn on the microphone to send paired camera frames."
        elif confirmed is None:
            status = "Waiting for a frame receipt from the detector."
        else:
            age = max(0, monotonic_ms() - confirmed[1]) // 1000
            status = f"Last confirmed frame captured {age} s ago · capture to reply {session.image_reply_ms} ms"
        self.status.setText(status)

    def hideEvent(self, event):
        for view in (self.local, self.received):
            view.display(None)
        super().hideEvent(event)
