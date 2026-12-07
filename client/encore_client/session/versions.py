"""The V1/V2 switch: which detection version the next session of a run uses.

V1 sends WebP and Opus over a WebSocket to the team's GPU server. V2 passes raw
samples to the fine-tuned models inside the app (session/device.py). A run
started with a server and a V2 model folder (see __main__.py) offers both: the
window's switch picks the version, and the next Start uses it, with nothing to
restart. A session that has started keeps its version until End.

Each button says whether its version can run: V1 asks the server's ``/readyz``
every few seconds (ServerProbe), V2 loads its models once (DeviceLoader).
"""
from __future__ import annotations

from http.client import HTTPException
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import ProxyHandler, build_opener

V1, V2 = "v1", "v2"
TITLES = {V1: "V1 · Server", V2: "V2 · On-device"}
# A version is "ready", "waiting" (V1's first check, V2's models loading) or "unavailable".
LABELS = {V1: {"ready": TITLES[V1], "waiting": "V1 · Checking…", "unavailable": "V1 · Unavailable"},
          V2: {"ready": TITLES[V2], "waiting": "V2 · Loading…", "unavailable": "V2 · Unavailable"}}


def readyz_url(server_url):
    """``ws://host:8765`` -> ``http://host:8765/readyz``: the session server answers both on one port."""
    parts = urlsplit(server_url)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    return urlunsplit((scheme, parts.netloc, parts.path.rstrip("/") + "/readyz", "", ""))


class ServerProbe:
    """Asks the V1 server's ``/readyz`` every ``interval_s`` on a background thread,
    while ``active`` (the window pauses it during a session, which reports its own link)."""

    def __init__(self, url, *, interval_s=3.0, timeout_s=2.0):
        self.url = url
        self.health_url = readyz_url(url)
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self.status = ("waiting", "")  # one tuple, so a reader never sees a state with another's detail
        self.active = True
        self._open = build_opener(ProxyHandler({})).open  # the server is local or tunnelled: never a proxy
        self._wake = Event()
        self._stop = Event()
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = Thread(target=self._run, name="encore-probe-v1", daemon=True)
            self._thread.start()

    def set_active(self, on):
        if on and not self.active:
            self._wake.set()  # check now, not at the end of the pause's interval
        self.active = on

    def _run(self):
        while not self._stop.is_set():
            if self.active:
                self.status = self.check()
            self._wake.wait(self.interval_s)
            self._wake.clear()

    def check(self):
        try:
            with self._open(self.health_url, timeout=self.timeout_s):
                return "ready", ""
        except HTTPError as exc:  # it answered: 503 with the reason (server.py check_path)
            try:
                reason = exc.read().decode("utf-8", "replace").strip()
            except (OSError, HTTPException):
                reason = ""
            return "unavailable", f"the server at {self.url} is not ready ({reason or exc.reason})"
        except (OSError, ValueError, HTTPException):
            return "unavailable", f"no answer from {self.url}"

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(self.timeout_s + 1)


class DeviceLoader:
    """The V2 models, loaded once on a background thread: YAMNet and the face helper
    take seconds, and the window should not wait for them while V1 is chosen."""

    def __init__(self, load):
        self._load = load  # () -> session.device.DeviceRuntime
        self.runtime = None
        self.error = None
        self._thread = None

    def request(self):
        if self._thread is None:
            self._thread = Thread(target=self._run, name="encore-load-v2", daemon=True)
            self._thread.start()

    def _run(self):
        try:
            self.runtime = self._load()
        except Exception as exc:  # shown on the switch; V1 keeps working
            self.error = str(exc) or type(exc).__name__

    @property
    def state(self):
        """"ready", "unavailable" or "waiting" (also before ``request()``)."""
        return "ready" if self.runtime is not None else "unavailable" if self.error is not None else "waiting"

    def stop(self):
        if self._thread is not None:
            self._thread.join()  # a load in progress finishes, so its face helper can be closed
        if self.runtime is not None:
            self.runtime.stop()


class Versions:
    """Both versions of one run. ``maker`` (__main__.SessionMaker) makes the sessions;
    ``use_selected()`` points it at the chosen version just before it makes one."""

    def __init__(self, maker, selected, *, server_url, server_options, loader, probe=None):
        self.maker = maker
        self.selected = selected
        self.server_url = server_url
        self.server_options = dict(server_options)  # V1's codecs
        self.loader = loader
        self.probe = probe or ServerProbe(server_url)
        loader.request()  # now, so choosing V2 later does not wait for the models
        self.probe.start()

    def select(self, name):
        if name not in TITLES:
            raise ValueError(f"unknown version {name!r}")
        self.selected = name

    def state(self, name):
        """``("ready" | "waiting" | "unavailable", detail)``."""
        if name == V1:
            return self.probe.status
        return self.loader.state, self.loader.error or ""

    def label(self, name):
        return LABELS[name][self.state(name)[0]]

    def blocked(self):
        """Why Start must wait for the chosen version, or None. Only V2 blocks: V1's
        session reaches the server at Start and says itself if it cannot connect."""
        if self.selected == V1:
            return None
        state, detail = self.state(V2)
        if state == "waiting":
            return "Loading the on-device models…"
        if state == "unavailable":
            return f"V2 is unavailable: {detail}"
        return None

    def warning(self):
        """What is wrong with the chosen version if Start is not blocked by it, or None."""
        state, detail = self.state(self.selected)
        if self.selected == V1 and state == "unavailable":
            return f"V1 is unavailable: {detail}."
        return None

    def describe(self, name):
        """A tooltip for the switch's button."""
        state, detail = self.state(name)
        if state == "unavailable":
            return f"{name.upper()} is unavailable: {detail}."
        if name == V1:
            if state == "waiting":
                return f"V1: checking the server at {self.server_url}…"
            return f"V1: the team's GPU server at {self.server_url} analyses the camera and microphone."
        if state == "waiting":
            return "V2: loading the on-device models…"
        return f"V2: {self.loader.runtime.model_name} on this computer. Nothing is uploaded."

    def stop(self):
        self.probe.stop()
        self.loader.stop()

    @property
    def stale(self):
        """The newest session was made for the other version."""
        return self.maker.version != self.selected

    def use_selected(self):
        """Make the maker's next sessions use the chosen version, which must be ready."""
        if self.selected == V1:
            self.maker.use_runtime(V1, self.server_url, None, **self.server_options)
        else:
            runtime = self.loader.runtime
            if runtime is None:
                raise RuntimeError("the V2 models are not loaded")
            self.maker.use_runtime(V2, runtime.url, runtime, camera_codec="rgb", audio_codec="pcm")
