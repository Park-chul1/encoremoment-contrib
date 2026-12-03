"""Desktop V2 passes capture buffers to a detector on a background thread."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Condition, Event, Thread

from encore_server.profiles import DEVICE, close
from encore_server.session import ServerSession


@dataclass
class Samples:
    header: dict
    pcm: bytes
    image: tuple[int, int, bytes] | None


class DeviceRuntime:
    """Load the models once. Each Start gets its own detector state and queue."""
    url = "inproc://device"

    def __init__(self, models, face_python):
        self.sound, self.face = DEVICE.load(models, face_python=face_python)
        self.config = DEVICE.config
        self.model_name = self.sound.name + (f" + {self.face.name}" if self.face else "")
        self.current = None

    def transport(self, session_id):
        previous = self.current
        if previous:
            previous.close()
        detector = ServerSession(session_id, self.sound, self.config, face_model=self.face, rules=DEVICE.rules())
        self.current = DeviceTransport(detector, previous.thread if previous else None)
        return self.current

    def stop(self):
        if self.current:
            self.current.close()
            self.current.thread.join()
        close(self.face)
        close(self.sound)


class DeviceTransport:
    """FIFO for ordered controls and up to two waiting media chunks, plus one in inference."""
    def __init__(self, detector, previous=None):
        self.detector = detector
        self._previous = previous
        self._ready = Condition()
        self._pending = deque()
        self._running_media = False
        self._dropped = 0
        self._stop = Event()
        self._results = Queue(maxsize=128)
        self.thread = Thread(target=self._run, name="encore-device", daemon=True)

    def start(self):
        self.thread.start()

    def send_samples(self, header, pcm, image):
        with self._ready:
            if self._stop.is_set():
                return False
            waiting = [i for i, item in enumerate(self._pending) if isinstance(item, Samples)]
            if len(waiting) >= 2:
                del self._pending[waiting[0]]
                self._dropped += 1
            self._pending.append(Samples(dict(header), bytes(pcm), image))
            self._ready.notify()
            return True

    def send_control(self, message):
        with self._ready:
            if self._stop.is_set():
                return False
            if message["kind"] == "control_update" and not message["enabled"]:
                sensor = message["sensor"]
                if sensor in ("microphone", "camera"):
                    self._discard_media(camera_only=sensor == "camera")
            self._pending.append(deepcopy(message))
            self._ready.notify()
            return True

    def _discard_media(self, camera_only=False):
        keep = deque(item for item in self._pending if not isinstance(item, Samples)
                     or (camera_only and item.image is None))
        self._dropped += len(self._pending) - len(keep)
        self._pending = keep

    @property
    def media_pending(self):
        with self._ready:
            return self._running_media or any(isinstance(item, Samples) for item in self._pending)

    def take_dropped(self):
        with self._ready:
            count, self._dropped = self._dropped, 0
            return count

    @property
    def backlogged(self):
        return not self._results.empty()

    def poll(self):
        out = []
        for _ in range(32):
            try:
                out.append(self._results.get_nowait())
            except Empty:
                break
        return out

    def _publish(self, kind, payload):
        while not self._stop.is_set():
            try:
                self._results.put((kind, payload), timeout=.1)
                return
            except Full:
                continue

    def _run(self):
        try:
            if self._previous:
                self._previous.join()  # a retired session may still be inside a model
                self._previous = None
            self._publish("open", None)
            while not self._stop.is_set():
                with self._ready:
                    self._ready.wait_for(lambda: self._pending or self._stop.is_set(), timeout=.1)
                    if self._stop.is_set():
                        break
                    item = self._pending.popleft() if self._pending else None
                    self._running_media = isinstance(item, Samples)
                if isinstance(item, Samples):
                    messages = self.detector.on_samples(item.header, item.pcm, item.image)
                elif item is None:
                    messages = self.detector.on_idle()
                else:
                    messages = self.detector.on_message(item)
                for message in messages:
                    self._publish("message", message)
                with self._ready:
                    self._running_media = False
        except Exception as exc:
            with self._ready:
                self._dropped += int(self._running_media)
                self._running_media = False
            self._publish("failed", f"On-device analysis failed: {exc}")
        finally:
            self.close()
            with self._ready:
                self._running_media = False
            self.detector.end(wait_for_face=True)

    def close(self):
        with self._ready:
            self._stop.set()
            self._discard_media()
            self._pending.clear()
            self._ready.notify_all()

    abort = close
