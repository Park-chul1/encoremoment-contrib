"""One place decides what each OS supports; the app and its tests follow it (PR #39, #40)."""

import ast
from pathlib import Path

import pytest

from encore_client.platform_support import (
    camera_source, camera_unavailable_reason, desktop_capture, microphone_buffer_ms, native_microphone_format, os_label,
    screen_capture_unavailable_reason,
)

PACKAGE = Path(__file__).resolve().parents[1] / "encore_client"


@pytest.mark.parametrize("platform, capture, native, buffer_ms, label", [
    ("linux", True, False, 100, "Linux"),
    ("darwin", True, True, 500, "macOS"),
    ("win32", False, False, 500, "Windows"),
    ("freebsd14", False, False, 500, "freebsd14"),
])
def test_each_os_gets_its_capabilities(platform, capture, native, buffer_ms, label):
    assert desktop_capture(platform) is capture
    assert native_microphone_format(platform) is native
    assert microphone_buffer_ms(platform) == buffer_ms
    assert os_label(platform) == label


def test_the_camera_reason_names_the_os_only_where_there_is_no_recorder():
    assert camera_unavailable_reason("linux") is None
    assert camera_unavailable_reason("darwin") is None
    assert camera_source("darwin") == "avfvideosrc"
    assert camera_source("linux") == "v4l2src"
    assert camera_source("win32") is None
    assert "Windows" in camera_unavailable_reason("win32")



def test_screen_recording_needs_linux_with_x11():
    x11 = {"DISPLAY": ":0", "XDG_SESSION_TYPE": "x11"}
    assert screen_capture_unavailable_reason("linux", x11) is None
    assert "Wayland" in screen_capture_unavailable_reason("linux", x11 | {"XDG_SESSION_TYPE": "wayland"})
    assert "X11" in screen_capture_unavailable_reason("linux", {})
    assert "macOS" in screen_capture_unavailable_reason("darwin", x11)
    assert "Windows" in screen_capture_unavailable_reason("win32", x11)

def test_without_an_argument_the_running_os_is_used(monkeypatch):
    import encore_client.platform_support as support
    monkeypatch.setattr(support.sys, "platform", "darwin")
    assert native_microphone_format() and desktop_capture()


def test_no_other_module_reads_sys_platform():
    """New platform checks belong in platform_support, so the README table stays true."""
    offenders = []
    for path in PACKAGE.rglob("*.py"):
        if path.name == "platform_support.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (isinstance(node, ast.Attribute) and node.attr == "platform"
                    and isinstance(node.value, ast.Name) and node.value.id == "sys"):
                offenders.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert not offenders, f"use encore_client.platform_support instead: {offenders}"


@pytest.mark.parametrize("sensor, media", [("camera", "video"), ("microphone", "audio")])
def test_mac_capture_requests_each_permission_once_until_decided(monkeypatch, sensor, media):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from encore_client.sensing.permissions import MacCapturePermission

    device = Mock()
    av = SimpleNamespace(AVCaptureDevice=device, AVMediaTypeAudio="audio", AVMediaTypeVideo="video",
                         AVAuthorizationStatusNotDetermined=0, AVAuthorizationStatusAuthorized=3)
    monkeypatch.setitem(sys.modules, "AVFoundation", av)
    permission = MacCapturePermission(sensor)
    device.authorizationStatusForMediaType_.return_value = 0
    assert permission.check() is None and permission.check() is None
    request = device.requestAccessForMediaType_completionHandler_
    request.assert_called_once()
    assert request.call_args.args[0] == media
    device.authorizationStatusForMediaType_.return_value = 3
    assert permission.check() is True
    device.authorizationStatusForMediaType_.return_value = 2
    assert permission.check() is False
    request.assert_called_once()


def test_recorder_uses_avfoundation_default_device_without_v4l2_properties(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from encore_client import platform_support
    from encore_client.clips import capture

    monkeypatch.setattr(platform_support.sys, "platform", "darwin")
    gst = Mock()
    monkeypatch.setattr(capture, "gst", lambda: gst)
    pipeline = gst.parse_launch.return_value
    camera = Mock()
    pipeline.get_by_name.side_effect = lambda name: camera if name == "camera" else Mock()
    capture.GstCamera(tmp_path)
    assert gst.parse_launch.call_args.args[0].startswith("avfvideosrc name=camera !")
    camera.set_property.assert_not_called()
