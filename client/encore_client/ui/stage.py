"""The main screen's three states: before Start, recording, and after End.

``Workspace`` (ui/workspace.py) decides which one shows; this module only has
the pieces they are built from. The highlights shown here are the same
``Highlight`` items as Tonight's Highlights (clips.highlights), so the order
and the play rules (only finalized, checked clips) are the same.
"""
from __future__ import annotations

from collections import Counter

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from .formatting import format_ms
from .theme import label


def reaction_name(kind: str) -> str:
    return kind.replace("_", " ").capitalize() if kind else "Reaction"


def level(intensity: float | None) -> str:
    if intensity is None:
        return ""
    return "high" if intensity >= 0.66 else "medium" if intensity >= 0.4 else "low"


def clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def duration_text(seconds: float) -> str:
    minutes = max(0, int(seconds)) // 60
    if minutes >= 60:
        return f"{minutes // 60} h {minutes % 60} min"
    return f"{minutes} min" if minutes else f"{max(0, int(seconds))} s"


def most_frequent(items) -> str:
    counts = Counter(h.type for h in items)
    if not counts:
        return "—"
    kind, n = counts.most_common(1)[0]
    return f"{reaction_name(kind)} ×{n}"


def _signature(items):
    """What a row shows: rebuild only when this changes, never on every refresh tick."""
    return tuple((h.event_id, h.type, None if h.intensity is None else round(h.intensity, 2),
                  h.timecode_ms, h.title, tuple(str(c.path) for c in h.playable)) for h in items)


class HighlightList(QWidget):
    """Compact rows: a play button, the reaction and its strength, the time and title."""
    play_requested = Signal(object)   # Path of a checked clip file

    def __init__(self, limit: int = 5, parent=None) -> None:
        super().__init__(parent)
        self.limit = limit
        self._shown = None
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(6)
        self.empty = label("Reactions will appear here as they happen.", "faint")
        self.box.addWidget(self.empty)

    def show_items(self, items) -> None:
        items = list(items)[: self.limit]
        signature = _signature(items)
        if signature == self._shown:
            return
        self._shown = signature
        while self.box.count() > 1:
            widget = self.box.takeAt(1).widget()
            if widget is not None:
                widget.deleteLater()
        self.empty.setVisible(not items)
        for h in items:
            self.box.addWidget(self._row(h))

    def _row(self, h) -> QFrame:
        row = QFrame()
        row.setObjectName("row")
        line = QHBoxLayout(row)
        line.setContentsMargins(8, 8, 12, 8)
        line.setSpacing(12)
        play = QPushButton("▶")
        play.setObjectName("play")
        play.setFixedSize(52, 40)
        play.setEnabled(bool(h.playable))
        play.setToolTip("Play the clip" if h.playable else h.clip_summary)
        if h.playable:
            play.clicked.connect(lambda _=False, p=h.playable[0].path: self.play_requested.emit(p))
        text = QVBoxLayout()
        text.setSpacing(1)
        strength = level(h.intensity)
        text.addWidget(label(reaction_name(h.type) + (f" · {strength} intensity" if strength else ""), "rowTitle"))
        sub = format_ms(h.timecode_ms) + (f" · {h.title}" if h.title else "")
        text.addWidget(label(sub, "caption"))
        line.addWidget(play)
        line.addLayout(text, 1)
        return row


class HighlightTiles(QWidget):
    """The top highlights as big play tiles (after End)."""
    play_requested = Signal(object)

    def __init__(self, limit: int = 2, parent=None) -> None:
        super().__init__(parent)
        self.limit = limit
        self._shown = None
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(6)
        self.empty = label("No reactions this session.", "faint")

    def show_items(self, items) -> None:
        items = list(items)[: self.limit]
        signature = _signature(items)
        if signature == self._shown:
            return
        self._shown = signature
        while self.grid.count():
            widget = self.grid.takeAt(0).widget()
            if widget is not None and widget is not self.empty:
                widget.deleteLater()
        if not items:
            self.grid.addWidget(self.empty, 0, 0)
            self.empty.show()
            return
        self.empty.hide()
        for col, h in enumerate(items):
            tile = QPushButton("▶")
            tile.setObjectName("tile")
            tile.setEnabled(bool(h.playable))
            tile.setToolTip("Play the clip" if h.playable else h.clip_summary)
            if h.playable:
                tile.clicked.connect(lambda _=False, p=h.playable[0].path: self.play_requested.emit(p))
            self.grid.addWidget(tile, 0, col)
            self.grid.addWidget(label(f"{reaction_name(h.type)} · {format_ms(h.timecode_ms)}"), 1, col,
                                Qt.AlignmentFlag.AlignLeft)
        for col in range(self.limit):
            self.grid.setColumnStretch(col, 1)


def stat_box(title: str) -> tuple[QFrame, object]:
    """A small box with a muted title and a big value; returns the box and the value label."""
    box = QFrame()
    box.setObjectName("stat")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(4)
    layout.addWidget(label(title, "caption"))
    value = label("—", "statValue", wrap=True)
    layout.addWidget(value)
    return box, value
