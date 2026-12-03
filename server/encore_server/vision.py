"""Paired RGB, JPEG or WebP samples on the desktop analysis stream."""
import io
import struct

from .worker import Worker

MAGIC = b"EMV1"
JPEG_MAGIC = b"EMJ1"
WEBP_MAGIC = b"EMW1"
WIDTH, HEIGHT = 320, 180
RGB_BYTES = WIDTH * HEIGHT * 3


def unpack_pair(packet):
    start, size = 16, RGB_BYTES
    if packet.startswith((JPEG_MAGIC, WEBP_MAGIC)) and len(packet) >= 20:
        start = 20
        size, = struct.unpack_from("!I", packet, 16)
        if not 0 < size <= RGB_BYTES:
            raise ValueError("invalid compressed image length")
    elif not packet.startswith(MAGIC):
        raise ValueError("invalid paired media")
    offset = start + size
    if len(packet) <= offset:
        raise ValueError("truncated paired media")
    generation, capture_ms = struct.unpack_from("!IQ", packet, 4)
    return generation, capture_ms, packet[start:offset], packet[offset:]


def decode_face_image(data, codec):
    from PIL import Image
    with Image.open(io.BytesIO(data), formats=(codec,)) as image:
        if image.size != (WIDTH, HEIGHT) or image.mode != "RGB" or getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"expected a single 320x180 color {codec} frame")
        return image.tobytes()


class FaceWorker(Worker):
    """A face model in its own environment (face_worker.py). A frame's scores by name, None without a face.

    ``smile``    MediaPipe Face Landmarker; ``laugh`` is its smile score (``model``: the task file)
    ``network``  the Landmarker and the fine-tuned network on its numbers (``extra``: mediapipe-head.json)
    ``convnext`` YuNet and the fine-tuned ConvNeXt (``model``: yunet.onnx, ``extra``: convnext.onnx)
    """

    NAMES = {"smile": "mediapipe-face", "network": "mediapipe-network", "convnext": "convnext-face"}

    def __init__(self, python, model, extra=None, *, kind="smile", device=None):
        """``device`` (``convnext`` only): auto, cuda or cpu, see face_worker.ConvNext."""
        from .models import sha256_file, tagged

        if device is not None and kind != "convnext":
            raise ValueError(f"{kind} face model takes no device")
        self.sha256 = sha256_file(extra or model)  # the file that decides the scores
        self.name = tagged(self.NAMES[kind], self.sha256)  # in source.model of face-assisted events
        args = [model, *([extra] if extra else []), *([device] if device else [])]
        super().__init__(python, "face_worker.py", kind, *args, what=f"{kind} face model")

    def __call__(self, rgb):
        return self.ask(rgb)
