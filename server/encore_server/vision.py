"""Paired demo media: EMV1, camera generation, image timestamp (both BE), RGB24, encore audio frame."""
import struct

from .worker import Worker

MAGIC = b"EMV1"
WIDTH, HEIGHT = 320, 180
RGB_BYTES = WIDTH * HEIGHT * 3


def unpack_pair(packet):
    offset = 16 + RGB_BYTES
    if len(packet) <= offset or packet[:4] != MAGIC:
        raise ValueError("invalid paired media")
    generation, capture_ms = struct.unpack_from("!IQ", packet, 4)
    return generation, capture_ms, packet[16:offset], packet[offset:]


class FaceWorker(Worker):
    """A face model in its own environment (face_worker.py). A frame's scores by name, None without a face.

    ``smile``    MediaPipe Face Landmarker; ``laugh`` is its smile score (``model``: the task file)
    ``network``  the Landmarker and the fine-tuned network on its numbers (``extra``: mediapipe-head.json)
    ``convnext`` YuNet and the fine-tuned ConvNeXt (``model``: yunet.onnx, ``extra``: convnext.onnx)
    """

    NAMES = {"smile": "mediapipe-face", "network": "mediapipe-network", "convnext": "convnext-face"}

    def __init__(self, python, model, extra=None, *, kind="smile"):
        from .models import sha256_file, tagged

        self.sha256 = sha256_file(extra or model)  # the file that decides the scores
        self.name = tagged(self.NAMES[kind], self.sha256)  # in source.model of face-assisted events
        super().__init__(python, "face_worker.py", kind, model, *([extra] if extra else []), what=f"{kind} face model")

    def __call__(self, rgb):
        return self.ask(rgb)
