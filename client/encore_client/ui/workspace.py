"""One workspace for actual session state, events and saved clip review.

Repeat Start/End (R11). With a ``session_factory``, Start after End creates a
fresh session (new ID, generations, cursor and controls) and hands it to every
part that held the old one: the session panel, Highlights, the camera control
and panel, the desktop recorder, the microphone switch and the audio sources
(``use_session``). Between sessions the microphone and camera are off, and the
previous session's unsaved capture is removed with its recorder; saved clips
and the clip index stay.
"""
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QStackedWidget,
                               QTabWidget, QVBoxLayout, QWidget)

from ..clips.deletion import DeletionManager
from ..clips.model import playable_path
from ..clips.panel import ClipPanel
from ..sensing.camera import CameraControl
from ..sensing.state import CameraState
from ..session.panel import SessionPanel
from ..session.session import STARTED, Conn
from ..session.versions import LABELS, V2
from .camera_panel import CameraPanel
from .capture_monitor import CaptureMonitor
from .formatting import format_ms
from .highlights import HighlightsPanel
from .stage import HighlightList, HighlightTiles, clock, duration_text, most_frequent, reaction_name, stat_box
from .theme import STYLESHEET, ResponsiveRow, card, divider, label, set_flag

ACTIVE = STARTED  # Start pressed, End not: a drop does not stop the devices
NARROW = 640      # the main screens: a centred column like a phone screen
WIDE = 1100       # the All highlights screen: tables and the clip player
MUTED_TEXT = ("Microphone: no sound at all, so reactions cannot be detected. "
              "Is this microphone muted in the system settings?")


class Workspace(QWidget):
    def __init__(self, session, driver, index_path, *, require_anchor=False, demo=False,
                 camera_device=None, recorder_factory=None, session_factory=None):
        """``session_factory``: returns a new, not yet started ``Session``. With it,
        Start after End begins a new session in the same run (R11); without it
        (a scenario run), a session ends the run."""
        super().__init__()
        self.setMinimumWidth(540)
        self.session = session
        self.index_path = index_path
        self.session_factory = session_factory
        self.session_users = []  # other holders of the session: each has use_session(session)
        self.microphone = None
        self.deletions = DeletionManager(index_path)
        self.recorder = None
        self.live_microphone = None
        self.echo = None   # EchoControl (R12), under the microphone control
        self.screen = None        # ScreenRecorder (clips/screen.py), with desktop capture
        self.screen_panel = None
        self.versions = None      # the V1/V2 switch (add_version_switch), with a server and V2 models
        self.version_buttons = {}
        self._camera_device = camera_device
        self._recorder_factory = recorder_factory
        if recorder_factory is not None:
            self.recorder = self._new_recorder(session)
            camera_device = self.recorder
        # Look (ui/theme.py, ui/stage.py): one screen per moment — before Start (a big
        # Start button), while recording (REC bar and the reactions so far) and after
        # End (a summary). Every control of before stays, in the same widgets with the
        # same texts: the device cards, the event table and the clip tabs sit in the
        # folded sections under the main screen.
        self.setObjectName("workspace")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(STYLESHEET)
        self._started_at = None        # monotonic time the session went live (REC clock)
        self._ended_at = None
        self._devices_pending = False  # turn on the chosen devices once the session is connected
        self._library_open = False     # the All highlights screen is showing
        self.session_panel = SessionPanel(session, driver, require_anchor=require_anchor,
                                          restartable=session_factory is not None)
        # Start after End makes a new session first; End stops the camera and the
        # microphone first, so their off controls go out and the server closes open
        # reactions before the stream closes (R11).
        self.session_panel.start_btn.clicked.disconnect()
        self.session_panel.start_btn.clicked.connect(self.start_session)
        self.session_panel.end_btn.clicked.disconnect()
        self.session_panel.end_btn.clicked.connect(self.end_session)
        for widget in (self.session_panel.title, self.session_panel.status,
                       self.session_panel.start_btn, self.session_panel.end_btn):
            _take(self.session_panel.layout(), widget)
        # Camera (R5, R6): real state from the media layer's device, or "unavailable".
        self.camera = self._new_camera(camera_device, session)
        self.camera_panel = CameraPanel(self.camera)
        self.camera_panel.indicator.setWordWrap(True)
        self.sensing = QLabel("Microphone: Off — capture unavailable")
        self.sensing.setWordWrap(True)
        self.aec_label = label(name="note", wrap=True)
        self.aec_label.hide()
        self.mic_muted = label(MUTED_TEXT, "warning", wrap=True)
        self.mic_muted.hide()
        self.recording_error = label(name="warning", wrap=True)
        self.recording_error.hide()
        self.camera_alert = label(name="warning", wrap=True)
        self.camera_alert.hide()
        self.play_event = QPushButton("Play selected reaction clip")
        self.play_event.setEnabled(False)
        self.play_event.clicked.connect(self.play_selected_event)
        self.session_panel.table.itemSelectionChanged.connect(self.refresh_event_link)
        self.session_panel.table.cellDoubleClicked.connect(lambda _row, _col: self.play_selected_event())
        self._style_events_table()
        self.tabs = QTabWidget()
        # Tonight's Highlights (R4): FINAL events by intensity, linked to saved clips.
        # Clip deletion (R7): journal and tombstones next to the clip index. The
        # server has no cleanup API yet, so only local cleanup is required.
        self.highlights = HighlightsPanel(session, index_path, deletions=self.deletions)
        self.tabs.addTab(self.highlights, "Tonight's Highlights")
        self.clips = ClipPanel(index_path, deletions=self.deletions)
        self.tabs.addTab(self.clips, "Saved clips")
        self.highlights.play_requested.connect(self.play_clip)
        self.highlights.table.setAlternatingRowColors(True)
        self.highlights.table.setShowGrid(False)
        self.highlights.table.verticalHeader().setDefaultSectionSize(30)
        self.highlights.layout().addStretch(1)

        column = self.column = QWidget()
        column.setMaximumWidth(NARROW)   # a narrow, centred column like a phone screen
        col = QVBoxLayout(column)
        col.setContentsMargins(20, 18, 20, 18)
        col.setSpacing(14)
        col.addStretch(1)   # with the stretch at the end: the screen sits in the middle of the window
        header = self.header = QHBoxLayout()
        header.addWidget(label("Encore Moment", "brand"))
        header.addStretch(1)
        self.state_pill = label("○ Ready", "pill")
        header.addWidget(self.state_pill)
        col.addLayout(header)
        col.addWidget(self.session_panel.status)   # shown only when something is wrong
        self.stage = QStackedWidget()
        self.idle_page = self._idle_page()
        self.live_page = self._live_page()
        self.ended_page = self._ended_page(restartable=session_factory is not None)
        self.library_page = self._library_page()
        for page in (self.idle_page, self.live_page, self.ended_page, self.library_page):
            self.stage.addWidget(page)
        _fit_stack(self.stage)
        col.addWidget(self.stage)
        for alert in (self.camera_alert, self.mic_muted, self.recording_error):
            col.addWidget(alert)
        if demo:
            col.addWidget(label("Demo: prerecorded contract messages; no camera, microphone or AI inference.",
                                "note", wrap=True))
        # The full event table (all phases, in time order), folded away by default.
        self.events_toggle, self.events_box = self._section(
            "Detailed event table", card(None, self.session_panel, self.play_event))
        col.addWidget(self.events_toggle)
        col.addWidget(self.events_box)
        # Devices with their full state, the session ID, and the clip tabs and player.
        self.sensors = ResponsiveRow()
        self.camera_card = card("Camera", self.camera_panel)
        self.camera_card.layout().addStretch(1)
        self.sensors.addWidget(self.camera_card)
        # The microphone control (add_microphone) and echo control (add_echo_control)
        # go into this card, under the sensing line.
        self.mic_card = card("Microphone", self.sensing, self.aec_label)
        self.mic_card.layout().addStretch(1)
        self.sensors.addWidget(self.mic_card)
        self.screen_card = None
        details = QWidget()
        box = QVBoxLayout(details)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)
        box.addWidget(self.sensors)
        self.session_panel.title.setObjectName("note")
        box.addWidget(self.session_panel.title)
        self.details_toggle, self.details = self._section("Devices and session", details)
        col.addWidget(self.details_toggle)
        col.addWidget(self.details)
        col.addStretch(1)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addStretch(1)
        outer.addWidget(column, 100)
        outer.addStretch(1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)

    # ---- the three screens ------------------------------------------------------------

    def _idle_page(self):
        """Before Start: one big button, and which devices it turns on."""
        start = self.session_panel.start_btn
        start.setText("▶  Start session")
        start.setObjectName("bigStart")
        start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_caption = label("", "caption")
        self.camera_chip = _chip("Camera", checkable=True)
        self.camera_chip.setToolTip("Turn the camera on with Start, to save audience clips.")
        self.mic_chip = _chip("Microphone")
        self.screen_chip = _chip("Screen", checkable=True)
        self.screen_chip.setToolTip("Record the screen with Start (Linux X11 only).")
        for chip in (self.camera_chip, self.screen_chip):
            chip.toggled.connect(lambda _on: self._refresh_chips())
        chips = QHBoxLayout()
        chips.setSpacing(8)
        chips.addStretch(1)
        for chip in (self.camera_chip, self.mic_chip, self.screen_chip):
            chips.addWidget(chip)
        chips.addStretch(1)
        page = card(None, spacing=12)
        layout = page.layout()
        layout.setContentsMargins(18, 26, 18, 16)
        layout.addWidget(start, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self.start_caption, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addLayout(chips)
        layout.addSpacing(6)
        layout.addWidget(divider())
        layout.addWidget(label("Reactions will appear here once the session starts.", "faint"), 0,
                         Qt.AlignmentFlag.AlignHCenter)
        return page

    def _live_page(self):
        """While recording: the REC bar with the device switches and End, then the reactions so far."""
        page = card(None, spacing=0)
        page.layout().setContentsMargins(0, 0, 0, 0)
        bar = QFrame()
        bar.setObjectName("recBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 10, 12, 10)
        row.setSpacing(8)
        self.rec_label = label("● REC 00:00:00", "rec")
        row.addWidget(self.rec_label)
        row.addStretch(1)
        self.camera_toggle = QPushButton("Camera")
        self.mic_toggle = QPushButton("Mic")
        for toggle in (self.camera_toggle, self.mic_toggle):
            toggle.setObjectName("recToggle")
            row.addWidget(toggle)
        self.camera_toggle.clicked.connect(self._toggle_camera)
        self.mic_toggle.clicked.connect(self._toggle_microphone)
        end = self.session_panel.end_btn
        end.setText("■  End")
        end.setObjectName("endBtn")
        row.addWidget(end)
        page.layout().addWidget(bar)
        body = QWidget()
        inner = QVBoxLayout(body)
        inner.setContentsMargins(16, 14, 16, 16)
        inner.setSpacing(10)
        inner.addWidget(label("Tonight's highlights", "section"))
        self.live_list = HighlightList(limit=5)
        self.live_list.play_requested.connect(self.play_clip)
        inner.addWidget(self.live_list)
        self.capture_monitor = None
        if self.recorder is not None:
            self.capture_monitor = CaptureMonitor()
            toggle, monitor = self._section("Camera diagnostics", self.capture_monitor)
            inner.addWidget(toggle)
            inner.addWidget(monitor)
            toggle.toggled.connect(lambda _on: self._refresh_monitor())
        page.layout().addWidget(body)
        return page

    def _ended_page(self, restartable):
        """After End: what happened, the top highlights, and where to go next."""
        page = card(None, spacing=10)
        layout = page.layout()
        layout.setContentsMargins(20, 22, 20, 18)
        layout.addWidget(label("✓", "check"), 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(label("Session ended", "bigTitle"), 0, Qt.AlignmentFlag.AlignHCenter)
        self.summary = label("", "caption")
        layout.addWidget(self.summary, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(6)
        stats = QHBoxLayout()
        stats.setSpacing(12)
        top_box, self.top_value = stat_box("Top reaction")
        frequent_box, self.frequent_value = stat_box("Most frequent")
        stats.addWidget(top_box, 1)
        stats.addWidget(frequent_box, 1)
        layout.addLayout(stats)
        layout.addSpacing(4)
        layout.addWidget(label("Tonight's highlights", "section"))
        self.tiles = HighlightTiles(limit=2)
        self.tiles.play_requested.connect(self.play_clip)
        layout.addWidget(self.tiles)
        layout.addSpacing(6)
        view_all = QPushButton("▦  View all highlights")
        view_all.setObjectName("bigStart")
        view_all.clicked.connect(lambda: self.open_details(self.highlights))
        layout.addWidget(view_all)
        links = QHBoxLayout()
        links.addStretch(1)
        save = QPushButton("⤓  Save clips")
        save.setObjectName("link")
        save.setToolTip("Saved clips: play, download, upload to YouTube or delete.")
        save.clicked.connect(lambda: self.open_details(self.clips))
        links.addWidget(save)
        self.new_session_btn = QPushButton("↻  New session")
        self.new_session_btn.setObjectName("link")
        self.new_session_btn.clicked.connect(self.start_session)
        self.new_session_btn.setVisible(restartable)
        links.addWidget(self.new_session_btn)
        links.addStretch(1)
        layout.addLayout(links)
        return page

    def _library_page(self):
        """All highlights, on a screen of their own: the highlights table and the saved
        clips with their player (the same tabs as before), and Back to where you were."""
        page = card(None, spacing=10)
        top = QHBoxLayout()
        back = QPushButton("←  Back")
        back.setObjectName("link")
        back.clicked.connect(self.close_library)
        top.addWidget(back)
        top.addStretch(1)
        top.addWidget(label("All highlights", "bigTitle"))
        top.addStretch(1)
        top.addSpacing(back.sizeHint().width())   # keeps the title centred
        page.layout().addLayout(top)
        page.layout().addWidget(self.tabs)
        return page

    def _section(self, title, content):
        """A folded section: a ▸ title button that shows or hides ``content``."""
        toggle = QPushButton(f"▸  {title}")
        toggle.setObjectName("disclosure")
        toggle.setCheckable(True)
        content.setVisible(False)

        def flip(on):
            toggle.setText(f"{'▾' if on else '▸'}  {title}")
            content.setVisible(on)
        toggle.toggled.connect(flip)
        return toggle, content

    def open_details(self, tab=None):
        """Show the All highlights screen, on ``tab`` (Highlights or Saved clips)."""
        if tab is not None:
            self.tabs.setCurrentWidget(tab)
        if not self._library_open:
            self._library_open = True
            self.column.setMaximumWidth(WIDE)   # room for the tables and the clip player
            self._refresh_stage()

    def close_library(self):
        if self._library_open:
            self._library_open = False
            self.clips.player.stop()
            self.column.setMaximumWidth(NARROW)
            self._refresh_stage()

    def _style_events_table(self):
        table = self.session_panel.table
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.verticalHeader().setDefaultSectionSize(30)
        self.session_panel.layout().setContentsMargins(0, 0, 0, 0)
        # Delivery counts are for diagnosis: a tooltip on the table, not a line of text.
        self.session_panel.counts.hide()

    def _new_recorder(self, session):
        recorder = self._recorder_factory(self.index_path, session, may_commit=self.deletions.may_commit_export)
        session.camera_frame = recorder.latest_face
        return recorder

    def _new_camera(self, device, session):
        """A camera control for one session: off, generation 0 (R5, R11)."""
        if device is None:
            return None
        return CameraControl(device, session, lambda: session.state in ACTIVE)

    def add_microphone(self, switch):
        """Show the microphone on/off control under the sensing line (R8)."""
        from .microphone import MicrophoneControl
        self.microphone = MicrophoneControl(switch)
        layout = self.mic_card.layout()
        layout.insertWidget(layout.indexOf(self.sensing) + 1, self.microphone)

    def add_screen_recording(self, recorder, unavailable_reason=None):
        """Show the Screen switch in its own card next to the camera (clips/screen.py)."""
        from .screen_panel import ScreenPanel
        self.screen = recorder
        self.screen_panel = ScreenPanel(recorder, unavailable_reason)
        self.screen_panel.indicator.setWordWrap(True)
        self.screen_card = card("Screen recording", self.screen_panel)
        self.screen_card.layout().addStretch(1)
        self.sensors.addWidget(self.screen_card)

    def add_echo_control(self, mode):
        """Show the echo cancellation switch and its requested/effective mode (R12).
        It replaces the plain status line and follows each new session."""
        from .echo import EchoControl
        self.echo = EchoControl(mode)
        self.session_users.append(mode)
        layout = self.mic_card.layout()
        layout.insertWidget(layout.indexOf(self.aec_label), self.echo)
        self.aec_label.hide()

    def add_version_switch(self, versions):
        """The V1/V2 switch in the header (session/versions.py). Start uses the version
        chosen; while a session runs, the switch shows its version and is locked."""
        self.versions = versions
        self.session_panel.start_blocked = versions.blocked
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        # In the window before the buttons are made, so they are measured with the stylesheet.
        self.header.insertWidget(self.header.indexOf(self.state_pill), box)
        group = QButtonGroup(box)
        for name, labels in LABELS.items():
            button = QPushButton(box)
            button.setObjectName("version")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.ensurePolished()
            widths = []
            for text in labels.values():   # as wide as its longest label, so a new label does not shift the header
                button.setText(text)
                widths.append(button.sizeHint().width())
            button.setMinimumWidth(max(widths))
            button.setText(versions.label(name))
            group.addButton(button)
            button.clicked.connect(lambda _checked=False, name=name: self.choose_version(name))
            row.addWidget(button)
            self.version_buttons[name] = button
        self.refresh()

    def choose_version(self, name):
        """The switch: the next Start uses ``name``. A session that runs keeps its own."""
        if self.versions is None or self.session.state not in (Conn.IDLE, Conn.ENDED):
            return
        self.versions.select(name)
        self.session_panel.refresh()
        self.refresh()

    def _refresh_versions(self):
        if self.versions is None:
            return
        locked = self.session.state not in (Conn.IDLE, Conn.ENDED)
        self.versions.probe.set_active(not locked)   # a running session reports its own connection
        for name, button in self.version_buttons.items():
            state, _detail = self.versions.state(name)
            _set_text(button, self.versions.label(name))
            # V2 without its models cannot run; V1 stays choosable, as its server may come back.
            button.setEnabled(not locked and not (name == V2 and state == "unavailable"))
            if button.isChecked() != (name == self.versions.selected):
                button.setChecked(name == self.versions.selected)
            tip = "End the session to switch versions." if locked else self.versions.describe(name)
            if button.toolTip() != tip:
                button.setToolTip(tip)

    def feed_audio(self, pcm, capture_ms):
        """Microphone PCM for the current session's camera recording (``on_pcm``)."""
        if self.recorder is not None:
            self.recorder.feed_audio(pcm, capture_ms)

    def start_session(self):
        """Start; after End, first replace the ended session with a new one (R11). So
        does a session not yet started when the V1/V2 switch has chosen the other version."""
        versions = self.versions
        if versions is not None and versions.blocked():
            return  # the chosen version is not ready (V2's models are loading or failed)
        state = self.session.state
        renew = state is Conn.ENDED or (state is Conn.IDLE and versions is not None and versions.stale)
        if renew and self.session_factory is not None:
            if self.session_panel.require_anchor and self.session.last_anchor is None:
                return  # no video open: the new session could not start either
            if versions is not None:
                versions.use_selected()
            self.use_session(self.session_factory())
        self.session_panel.start()  # the devices follow on the next refresh, as for the first session
        self._devices_pending = self.session.state in ACTIVE

    def use_session(self, session):
        """Hand a new, not yet started session to everything that held the old one.

        Nothing of the old session carries over: its devices are closed, its
        recorder (and the unsaved capture in it) is shut down, its stream is
        closed and its log file is closed. The camera control is new, so camera
        generations start again at 0 like the session's own.
        """
        old = self.session
        if old.state not in (Conn.IDLE, Conn.ENDED):
            raise RuntimeError(f"use_session() while the session is {old.state.value}; end it first")
        if session.state is not Conn.IDLE:
            raise RuntimeError("use_session() needs a session that has not started")
        if self.camera is not None:
            self.camera.stop_for_session_end()  # already off after End; closes it otherwise
        if self.microphone is not None:
            self.microphone.switch.use_session(session)  # closes the device first
        if self.live_microphone is not None:
            self.live_microphone.use_session(session)
        for user in self.session_users:
            user.use_session(session)
        camera_device = self._camera_device
        if self.recorder is not None:
            old.camera_frame = None
            self.recorder.shutdown()  # removes the old session's unsaved capture
            self.recorder = self._new_recorder(session)
            camera_device = self.recorder
        old.end()
        old.log.close()
        self.session = session
        self.camera = self._new_camera(camera_device, session)
        self.camera_panel.camera = self.camera
        self.session_panel.use_session(session)
        self.highlights.use_session(session)
        self._started_at = self._ended_at = None
        self.refresh()

    def end_session(self):
        if self.screen is not None:
            self.screen.turn_off()
        if self.camera is not None:
            self.camera.stop_for_session_end()
        if self.microphone is not None:
            self.microphone.switch.turn_off()  # closes the device, then tells the server
        self.session_panel.end()
        self.refresh()

    def _refresh_monitor(self):
        if self.capture_monitor is None:
            return
        visible = self.capture_monitor.isVisible()
        if self.session.monitor_frames and not visible:
            self.session.clear_frame_receipts()
        self.session.monitor_frames = visible
        if visible:
            self.capture_monitor.refresh(self.recorder, self.session)

    def refresh(self):
        if self.camera is not None and self.session.state not in ACTIVE:
            self.camera.stop_for_session_end()   # the session ended or dropped out of Start
        if self.recorder is not None:
            self.recorder.poll(self.session.view.events.values())
            error = self.recorder.error
            self.recording_error.setText(f"Clip recording: {error}" if error else "")
            self.recording_error.setVisible(bool(error))
        self.camera_panel.refresh()
        if self.microphone is not None:
            self.microphone.refresh()
        if self.microphone is not None:
            # The microphone control says the state; the longer how-it-works line
            # stays available as the card's tooltip.
            self.sensing.hide()
            self.mic_card.setToolTip(self.sensing.text())
        if self.echo is not None:
            self.echo.refresh()
            self.echo.setVisible(self.echo.mode.available)  # no player, nothing to switch
        elif self.live_microphone is not None:
            self.aec_label.setText(f"Echo cancellation: {self.live_microphone.aec_status}")
            self.aec_label.setVisible(True)
            # Only while the microphone is on: its zeros from before it was turned off are stale.
            self.mic_muted.setVisible(self.session.state in ACTIVE and self.live_microphone.muted
                                      and self.session.view.sensors["microphone"].enabled)
        self.deletions.tick()
        if self.screen is not None:
            active = self.session.state in ACTIVE
            if not active and self.screen.on:
                self.screen.turn_off()   # the session ended or dropped out of Start
            self.screen.sessions.add(self.session.session_id)
            self.screen.poll()
            self.screen_panel.refresh(active)
        self.clips.sync()
        self.refresh_event_link()
        self.highlights.refresh()
        self.highlights.setEnabled(not self.session.stale)
        self.session_panel.table.setToolTip(self.session_panel.counts.text())
        _fit_rows(self.session_panel.table, 3, 8)
        _fit_rows(self.highlights.table, 2, 6)
        self._refresh_stage()

    # ---- the main screen ----------------------------------------------------------------

    def _refresh_stage(self):
        """Pick the screen for the session's state and fill it. Every write below is
        guarded or idempotent: changing a widget on every tick made the window shake."""
        state = self.session.state
        now = time.monotonic()
        if state in ACTIVE and self._started_at is None:
            self._started_at = now
        if state is Conn.ENDED and self._started_at is not None and self._ended_at is None:
            self._ended_at = now
        if self._devices_pending and state is Conn.CONNECTED:
            self._devices_pending = False
            self._turn_on_chosen_devices()
        elif state not in ACTIVE:
            self._devices_pending = False

        live = state in ACTIVE or state is Conn.ENDING
        page = self.live_page if live else self.ended_page if state is Conn.ENDED else self.idle_page
        if self._library_open:
            page = self.library_page
        if self.stage.currentWidget() is not page:
            self.stage.setCurrentWidget(page)
            _fit_stack(self.stage)
        self._refresh_monitor()
        idle = page in (self.idle_page, self.library_page)   # no event table before Start (or over the library)
        self.events_toggle.setHidden(idle)
        self.events_box.setHidden(idle or not self.events_toggle.isChecked())

        # Something wrong with the connection (dropped, reconnecting, ending, catching up)
        status = self.session_panel.status
        wrong = (state in (Conn.DISCONNECTED, Conn.RECONNECTING, Conn.ENDING) or self.session.stale
                 or (state is Conn.ENDED and self.session.end_settled is False))
        status.setHidden(not wrong)

        elapsed = (self._ended_at or now) - self._started_at if self._started_at is not None else 0
        pill = ("○ Ready" if state is Conn.IDLE else "Connecting…" if state is Conn.CONNECTING
                else "● Live" if state in ACTIVE else "Ending…" if state is Conn.ENDING else "Ended")
        _set_text(self.state_pill, pill)
        self._refresh_versions()
        blocked = self.versions.blocked() if self.versions is not None else None
        if self.new_session_btn.isEnabled() == bool(blocked):
            self.new_session_btn.setEnabled(not blocked)
        if self.new_session_btn.toolTip() != (blocked or ""):
            self.new_session_btn.setToolTip(blocked or "")
        items = self.highlights.items
        if page is self.library_page:
            pass
        elif page is self.idle_page:
            self._refresh_chips()
        elif page is self.live_page:
            _set_text(self.rec_label, f"● REC {clock(elapsed)}")
            self._refresh_toggles()
            self.live_list.show_items(items)
        else:
            count = len(items)
            _set_text(self.summary, f"Total {duration_text(elapsed)} · "
                                    f"{count} reaction{'' if count == 1 else 's'}")
            top = items[0] if items else None
            _set_text(self.top_value, f"{reaction_name(top.type)} at {format_ms(top.timecode_ms)}" if top else "—")
            self.top_value.setToolTip((top.title or "") if top else "")
            _set_text(self.frequent_value, most_frequent(items))
            self.tiles.show_items(items)

        message = self.camera.message if self.camera is not None else None
        alert = f"Camera: {message}" if message and self.camera.state is CameraState.ERROR else ""
        _set_text(self.camera_alert, alert)
        self.camera_alert.setHidden(not alert)

    def _refresh_chips(self):
        """The idle screen's device chips and the line under Start that says what Start turns on."""
        has_camera = self.camera is not None
        self.camera_chip.setEnabled(has_camera)
        if not has_camera and self.camera_chip.isChecked():
            self.camera_chip.setChecked(False)
        _set_text(self.camera_chip, "Camera on" if self.camera_chip.isChecked() else "Camera off")
        has_mic = self.microphone is not None   # the microphone always starts with the session
        self.mic_chip.setEnabled(has_mic)
        if self.mic_chip.isChecked() != has_mic:
            self.mic_chip.setChecked(has_mic)
        _set_text(self.mic_chip, "Microphone on" if has_mic else "No microphone")
        can_screen = self.screen_panel is not None and self.screen_panel.unavailable_reason is None
        self.screen_chip.setEnabled(can_screen)
        if not can_screen and self.screen_chip.isChecked():
            self.screen_chip.setChecked(False)
        self.screen_chip.setToolTip(self.screen_panel.detail.text() if self.screen_panel is not None
                                    and not can_screen else "Record the screen with Start.")
        _set_text(self.screen_chip, "Screen on" if self.screen_chip.isChecked() else "Screen off")
        on = [name for name, chosen in (("the microphone", has_mic), ("the camera", self.camera_chip.isChecked()),
                                        ("screen recording", self.screen_chip.isChecked())) if chosen]
        text = ("Starting turns on " + " and ".join(on) + (" together." if len(on) > 1 else ".")) if on \
            else "Start a session to detect reactions."
        note = (self.versions.blocked() or self.versions.warning()) if self.versions is not None else None
        _set_text(self.start_caption, note or text)

    def _turn_on_chosen_devices(self):
        """After Start, once connected: the camera and screen the idle chips chose (the
        microphone follows the session by itself). The camera stays an explicit choice."""
        if self.camera_chip.isChecked() and self.camera is not None:
            self.camera_panel.enable()
        if self.screen_chip.isChecked() and self.screen_panel is not None and not self.screen.on:
            self.screen_panel.toggle()

    def _refresh_toggles(self):
        camera_on = self.camera is not None and self.camera.state in (CameraState.ON, CameraState.STARTING)
        self.camera_toggle.setEnabled(self.camera is not None and self.session.state in ACTIVE)
        set_flag(self.camera_toggle, "on", camera_on)
        _set_text(self.camera_toggle, "Camera on" if camera_on else "Camera off")
        mic_on = self.microphone is not None and self.microphone.switch.enabled
        self.mic_toggle.setEnabled(self.microphone is not None and self.microphone.switch.can_toggle)
        set_flag(self.mic_toggle, "on", mic_on)
        _set_text(self.mic_toggle, "Mic on" if mic_on else "Mic off")

    def _toggle_camera(self):
        if self.camera is None:
            return
        if self.camera.state in (CameraState.ON, CameraState.STARTING):
            self.camera_panel.stop()
        else:
            self.camera_panel.enable()
        self._refresh_toggles()

    def _toggle_microphone(self):
        if self.microphone is not None:
            self.microphone._clicked()
            self._refresh_toggles()

    def _selected_event_clip(self):
        table = self.session_panel.table
        event = table.item(table.currentRow(), table.columnCount() - 1)
        if event is None or self.session.stale:
            return None
        matching = sorted((clip for clip in self.clips.clips
                           if clip.session_id == self.session.session_id and event.text() in clip.event_ids),
                          key=lambda clip: (clip.part, clip.clip_id))
        for clip in matching:
            path = playable_path(clip, self.clips.index_path.parent)
            if path is not None:
                return path
        return None

    def refresh_event_link(self):
        self.play_event.setEnabled(self._selected_event_clip() is not None)

    def play_selected_event(self):
        path = self._selected_event_clip()
        if path is not None:
            self.play_clip(path)

    def play_clip(self, path):
        """Play a highlight's clip with the Saved clips player (pauses the content player).

        With the film player, the clip shows in its big video area (ui/clip_stage.py);
        without it (--no-player), under the Saved clips buttons."""
        self.open_details(self.clips)
        self.clips.play_file(path)

    def shutdown(self):
        dialog = getattr(self.clips, "upload_dialog", None)
        if dialog is not None:
            dialog.reject()
        self.timer.stop()
        self.session_panel.timer.stop()
        if self.camera is not None:
            self.camera.stop_for_session_end()
        if self.recorder is not None:
            self.session.camera_frame = None
            self.recorder.shutdown()
        if self.screen is not None:
            self.screen.turn_off()
        self.clips.player.stop()
        self.session.end()
        self.session.log.close()


def _take(layout, widget):
    """Remove ``widget`` from ``layout`` or a layout nested in it, so it can move to another."""
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item.widget() is widget:
            layout.takeAt(i)
            return True
        if item.layout() is not None and _take(item.layout(), widget):
            return True
    return False


def _fit_rows(table, fewest, most):
    """Make ``table`` as tall as its rows (at least ``fewest``, at most ``most``; it
    scrolls beyond that), so no screen of empty table pushes what follows out of sight."""
    rows = min(max(table.rowCount(), fewest), most)
    header = table.horizontalHeader().sizeHint().height()
    if getattr(table, "_fitted", None) == (rows, header):
        return  # only when the rows or the header's size change, not on every refresh tick
    table._fitted = (rows, header)
    table.setFixedHeight(header + rows * table.verticalHeader().defaultSectionSize()
                         + 2 * table.frameWidth() + 2)


def _chip(text, checkable=False):
    """A small on/off pill. A chip the user cannot change still shows on/off, but ignores clicks."""
    chip = QPushButton(text)
    chip.setObjectName("chip")
    chip.setCheckable(True)
    if not checkable:
        chip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return chip


def _set_text(widget, text):
    """Set a label's or button's text only when it changed (no relayout on every tick)."""
    if widget.text() != text:
        widget.setText(text)


def _fit_stack(stack):
    """Size a QStackedWidget to the page it shows, not to its tallest page (which
    left a short page, like the Start screen, padded with empty space)."""
    from PySide6.QtWidgets import QSizePolicy
    for i in range(stack.count()):
        page = stack.widget(i)
        policy = QSizePolicy.Policy.Preferred if page is stack.currentWidget() else QSizePolicy.Policy.Ignored
        page.setSizePolicy(policy, policy)
    stack.adjustSize()
