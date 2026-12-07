"""The workspace's look: a dark page with deep-red accents, one stylesheet.

Only appearance lives here. Widgets keep their own names and texts; the
workspace (ui/workspace.py) arranges them. The colours are fixed rather than
taken from the system palette, so the app looks the same on macOS (light or
dark mode), Windows and Ubuntu.
"""
from __future__ import annotations

from PySide6.QtWidgets import QBoxLayout, QFrame, QLabel, QVBoxLayout, QWidget

PAGE = "#151515"
SURFACE = "#1e1e1e"      # cards
RAISED = "#262626"       # rows, stat boxes, tiles, chips
BORDER = "#2f2f2f"
TEXT = "#ececec"
MUTED = "#9b9b9b"
FAINT = "#6e6e6e"
ACCENT = "#a8352f"       # the big buttons
ACCENT_HOVER = "#bd4038"
ACCENT_TEXT = "#e8665c"  # the app name, REC, a camera or microphone that is on
REC_BG = "#3a1616"
REC_BORDER = "#5a2420"
OK = "#5cc26b"

STYLESHEET = f"""
QWidget#workspace {{ background: {PAGE}; }}
QWidget#workspace QWidget {{ color: {TEXT}; }}
QWidget#workspace QLabel {{ background: transparent; }}
QWidget#workspace QDialog {{ background: {SURFACE}; }}

QWidget#workspace QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 14px; }}
QWidget#workspace QFrame#recBar {{ background: {REC_BG}; border: none; border-bottom: 1px solid {REC_BORDER};
    border-top-left-radius: 14px; border-top-right-radius: 14px; }}
QWidget#workspace QFrame#row, QWidget#workspace QFrame#stat {{ background: {RAISED}; border: none; border-radius: 10px; }}
QWidget#workspace QFrame#divider {{ background: {BORDER}; border: none; max-height: 1px; min-height: 1px; }}

QWidget#workspace QLabel#brand {{ color: {ACCENT_TEXT}; font-size: 20px; font-weight: 600; }}
QWidget#workspace QLabel#pill {{ color: {MUTED}; border: 1px solid {BORDER}; border-radius: 11px; padding: 3px 10px; }}
QWidget#workspace QLabel#cardTitle {{ color: {MUTED}; font-size: 12px; font-weight: 600; }}
QWidget#workspace QLabel#section {{ font-size: 14px; font-weight: 600; }}
QWidget#workspace QLabel#note {{ color: {MUTED}; font-size: 12px; }}
QWidget#workspace QLabel#caption {{ color: {MUTED}; }}
QWidget#workspace QLabel#faint {{ color: {FAINT}; }}
QWidget#workspace QLabel#rec {{ color: {ACCENT_TEXT}; font-size: 16px; font-weight: 600; }}
QWidget#workspace QLabel#check {{ color: {OK}; font-size: 30px; }}
QWidget#workspace QLabel#bigTitle {{ font-size: 20px; font-weight: 600; }}
QWidget#workspace QLabel#statValue {{ font-size: 18px; font-weight: 600; }}
QWidget#workspace QLabel#rowTitle {{ font-weight: 600; }}
QWidget#workspace QLabel#warning {{ color: #ffb4ab; background: #3a1714; border: 1px solid #6b2a24;
    border-radius: 10px; padding: 8px 10px; }}

QWidget#workspace QPushButton {{
    background: {RAISED}; color: {TEXT}; border: 1px solid #3a3a3a; border-radius: 8px;
    padding: 6px 14px; min-height: 18px;
}}
QWidget#workspace QPushButton:hover {{ background: #303030; }}
QWidget#workspace QPushButton:pressed {{ background: #383838; }}
QWidget#workspace QPushButton:disabled {{ color: {FAINT}; background: #1c1c1c; border-color: {BORDER}; }}

QWidget#workspace QPushButton#bigStart {{
    background: {ACCENT}; color: white; border: 1px solid {ACCENT}; border-radius: 26px;
    font-size: 17px; font-weight: 600; padding: 14px 34px; min-height: 22px;
}}
QWidget#workspace QPushButton#bigStart:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QWidget#workspace QPushButton#bigStart:disabled {{ background: #3a2321; border-color: #3a2321; color: #9a7a77; }}

QWidget#workspace QPushButton#chip {{ border-radius: 14px; padding: 4px 12px; color: {MUTED}; background: {RAISED}; border: 1px solid {BORDER}; }}
QWidget#workspace QPushButton#chip:checked {{ color: {TEXT}; border-color: #4a4a4a; background: #2e2e2e; }}
QWidget#workspace QPushButton#chip:disabled {{ color: {FAINT}; background: #1c1c1c; }}
QWidget#workspace QPushButton#version {{ border-radius: 12px; padding: 3px 10px; color: {MUTED}; background: transparent;
    border: 1px solid {BORDER}; }}
QWidget#workspace QPushButton#version:hover {{ color: {TEXT}; }}
QWidget#workspace QPushButton#version:checked {{ color: {TEXT}; background: {RAISED}; border-color: {ACCENT_TEXT}; }}
QWidget#workspace QPushButton#version:disabled {{ color: {FAINT}; background: transparent; }}
QWidget#workspace QPushButton#version:checked:disabled {{ color: {TEXT}; background: {RAISED}; border-color: #4a4a4a; }}

QWidget#workspace QPushButton#recToggle {{ background: transparent; border: 1px solid {REC_BORDER}; border-radius: 8px;
    color: {MUTED}; padding: 4px 10px; }}
QWidget#workspace QPushButton#recToggle[on="true"] {{ color: {ACCENT_TEXT}; border-color: {ACCENT_TEXT}; }}
QWidget#workspace QPushButton#recToggle:disabled {{ color: {FAINT}; border-color: #3a2321; }}
QWidget#workspace QPushButton#endBtn {{ background: transparent; border: 1px solid {REC_BORDER}; border-radius: 8px;
    color: {ACCENT_TEXT}; padding: 4px 12px; }}
QWidget#workspace QPushButton#endBtn:hover {{ background: #4a1c1a; }}
QWidget#workspace QPushButton#endBtn:disabled {{ color: {FAINT}; border-color: #3a2321; }}

QWidget#workspace QPushButton#play {{ background: #3a1a1e; border: none; border-radius: 8px; font-size: 15px; }}
QWidget#workspace QPushButton#play:hover {{ background: #4b2127; }}
QWidget#workspace QPushButton#play:disabled {{ background: #232323; color: {FAINT}; }}
QWidget#workspace QPushButton#tile {{ background: {RAISED}; border: none; border-radius: 12px; font-size: 22px; min-height: 84px; }}
QWidget#workspace QPushButton#tile:hover {{ background: #303030; }}
QWidget#workspace QPushButton#tile:disabled {{ color: {FAINT}; }}

QWidget#workspace QPushButton#link, QWidget#workspace QPushButton#disclosure {{
    background: transparent; border: none; color: {MUTED}; padding: 4px 6px; text-align: left;
}}
QWidget#workspace QPushButton#link:hover, QWidget#workspace QPushButton#disclosure:hover {{ color: {TEXT}; }}

QWidget#workspace QTableWidget, QWidget#workspace QListWidget {{
    background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 10px;
    alternate-background-color: #222222; gridline-color: transparent;
    selection-background-color: #4a2125; selection-color: {TEXT};
}}
QWidget#workspace QTableWidget::item, QWidget#workspace QListWidget::item {{ padding: 5px 6px; }}
QWidget#workspace QHeaderView::section {{
    background: {RAISED}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
    padding: 6px 8px; font-weight: 600;
}}
QWidget#workspace QTableCornerButton::section {{ background: {RAISED}; border: none; }}

QWidget#workspace QTabWidget::pane {{ border: none; }}
QWidget#workspace QTabBar::tab {{
    background: transparent; color: {MUTED}; padding: 6px 14px; margin-right: 4px;
    border: 1px solid transparent; border-radius: 8px;
}}
QWidget#workspace QTabBar::tab:selected {{ background: {RAISED}; color: {TEXT}; font-weight: 600; }}

QWidget#workspace QLineEdit, QWidget#workspace QComboBox, QWidget#workspace QSpinBox,
QWidget#workspace QDoubleSpinBox {{
    background: {RAISED}; color: {TEXT}; border: 1px solid #3a3a3a; border-radius: 6px; padding: 3px 6px;
}}
QWidget#workspace QComboBox QAbstractItemView {{ background: {RAISED}; color: {TEXT}; selection-background-color: #4a2125; }}
QWidget#workspace QScrollBar:vertical {{ background: {PAGE}; width: 10px; }}
QWidget#workspace QScrollBar::handle:vertical {{ background: #3a3a3a; border-radius: 5px; min-height: 30px; }}
QWidget#workspace QScrollBar::add-line:vertical, QWidget#workspace QScrollBar::sub-line:vertical {{ height: 0; }}
"""


def card(title: str | None = None, *widgets: QWidget, spacing: int = 8) -> QFrame:
    """A dark rounded card with an optional small title and the widgets stacked inside."""
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(spacing)
    if title:
        heading = QLabel(title)
        heading.setObjectName("cardTitle")
        layout.addWidget(heading)
    for widget in widgets:
        layout.addWidget(widget)
    return frame


def label(text: str = "", name: str | None = None, *, wrap: bool = False) -> QLabel:
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("divider")
    return line


def set_flag(widget: QWidget, name: str, value: bool) -> None:
    """Set a style property (e.g. a toggle's ``on``) and restyle, only when it changes:
    restyling on every refresh tick re-lays the window out and makes it shake."""
    if widget.property(name) == value:
        return
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class ResponsiveRow(QWidget):
    """Cards side by side when there is room, stacked in a narrow window or dock."""

    def __init__(self, breakpoint: int = 760, parent=None) -> None:
        super().__init__(parent)
        self.breakpoint = breakpoint
        self.box = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self.box.setContentsMargins(0, 0, 0, 0)
        self.box.setSpacing(12)

    def addWidget(self, widget: QWidget) -> None:
        self.box.addWidget(widget, 1)

    def resizeEvent(self, event) -> None:
        # A gap between the two switch points (hysteresis): a width near the
        # breakpoint must not flip the layout back and forth, which made the
        # window shake when the new height brought a scroll bar and back.
        width = event.size().width()
        wide = self.box.direction() == QBoxLayout.Direction.LeftToRight
        if wide and width < self.breakpoint - 40:
            self.box.setDirection(QBoxLayout.Direction.TopToBottom)
        elif not wide and width >= self.breakpoint + 40:
            self.box.setDirection(QBoxLayout.Direction.LeftToRight)
        super().resizeEvent(event)
