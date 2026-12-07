"""Which desktop capabilities this operating system has.

Every platform decision of the PC app lives here, so the app, its tests and the
README agree. Each function takes an optional ``platform`` (a ``sys.platform``
value) so tests can ask about another OS without patching ``sys.platform``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


def _name(platform: str | None) -> str:
    return platform or sys.platform


def camera_source(platform: str | None = None) -> str | None:
    name = _name(platform)
    if name == "darwin":
        return "avfvideosrc"
    if name.startswith("linux"):
        return "v4l2src"
    return None


def desktop_capture(platform: str | None = None) -> bool:
    return camera_source(platform) is not None


def needs_media_permission(platform: str | None = None) -> bool:
    return _name(platform) == "darwin"


def native_microphone_format(platform: str | None = None) -> bool:
    """macOS: Qt's own 16 kHz conversion delivers about 27% too few samples (500 ms of
    audio per ~683 ms, PR #40), so capture the device's native format and resample with soxr."""
    return _name(platform) == "darwin"


def microphone_buffer_ms(platform: str | None = None) -> int:
    """The Qt microphone buffer. Qt 6.8's PulseAudio source asks the server for
    fragments of this size and reads on a timer of the same period. Linux used
    500 ms: every 500 ms chunk then left ~350 ms after its end, because the first
    150 ms were discarded (``SETTLE_MS``). 100 ms reads keep that under 100 ms.
    Other systems keep 500 ms; their read periods were not measured."""
    return 100 if _name(platform).startswith("linux") else 500


def os_label(platform: str | None = None) -> str:
    name = _name(platform)
    if name == "darwin":
        return "macOS"
    if name.startswith("win"):
        return "Windows"
    if name.startswith("linux"):
        return "Linux"
    return name


def camera_unavailable_reason(platform: str | None = None) -> str | None:
    """Why the camera cannot record on this OS, or None where it can."""
    if desktop_capture(platform):
        return None
    return f"not supported on {os_label(platform)} yet; camera capture is available on Linux and macOS"


def screen_capture_unavailable_reason(platform: str | None = None, environ=None) -> str | None:
    """Why the screen cannot be recorded for clips (``clips/screen.py``, GStreamer
    ``ximagesrc``), or None: it needs Linux with an X11 session, not Wayland."""
    environ = os.environ if environ is None else environ
    if not _name(platform).startswith("linux"):
        return f"not supported on {os_label(platform)} yet; screen recording needs Linux (X11)"
    if environ.get("XDG_SESSION_TYPE") == "wayland" or not environ.get("DISPLAY"):
        return "screen recording needs an X11 desktop session (not Wayland)"
    return None


def default_event_db(platform: str | None = None) -> Path:
    name = _name(platform)
    if name == "win32":
        state = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    elif name == "darwin":
        state = Path.home() / "Library" / "Application Support"
    else:
        state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state"
    return Path(state) / "encore-client" / "sessions.sqlite3"


def user_config_directory(platform: str | None = None) -> Path:
    """Directory for the user's Encore Moment app configuration."""
    name = _name(platform)
    if name == "win32":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming")
    elif name == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "EncoreMoment"


def credential_store(platform: str | None = None):
    """Open the native OS credential store without falling back to a plaintext backend."""
    name = _name(platform)
    if name == "darwin":
        from keyring.backends.macOS import Keyring
    elif name == "win32":
        from keyring.backends.Windows import WinVaultKeyring as Keyring
    else:
        from keyring.backends.SecretService import Keyring
    return Keyring()
