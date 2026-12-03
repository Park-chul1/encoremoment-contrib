"""Face models, run by vision.FaceWorker in their own environment: 320x180 RGB frames in, JSON scores out.

Run as a script; it imports nothing from the package. The geometry is the one the models were trained with
(server/tools/face_data.py and face_head.py; test_face_worker.py compares them). Of several faces, each score is
the highest among them: the strongest face counts.
"""

import json
import math
import os
import sys

import numpy as np

WIDTH, HEIGHT = 320, 180
RGB_BYTES = WIDTH * HEIGHT * 3
OUTPUTS = ("laugh", "startled")
MAX_FACES = 4
CROP = 112  # side of a face crop for ConvNeXt


def crop_matrix(box, right_eye, left_eye, side=CROP, margin=1.3):
    """The 2x3 matrix from a frame to a face crop: the face's box, a bit larger, turned so that the eyes are level."""
    x, y, w, h = (float(v) for v in box)
    angle = math.atan2(float(left_eye[1]) - float(right_eye[1]), float(left_eye[0]) - float(right_eye[0]))
    scale = side / (margin * max(w, h, 1.0))
    c, s = scale * math.cos(angle), scale * math.sin(angle)
    cx, cy = x + w / 2, y + h / 2
    return np.array([[c, s, side / 2 - c * cx - s * cy], [-s, c, side / 2 + s * cx - c * cy]], np.float64)


def pose(matrix):
    """Yaw, pitch and roll (radians) of a face from MediaPipe's 4x4 matrix."""
    r = np.asarray(matrix, float)[:3, :3]
    r = r / np.maximum(np.linalg.norm(r, axis=0, keepdims=True), 1e-9)
    return [math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])), math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])]


class Network:
    """The small fine-tuned network, as its JSON file holds it: numbers by name in, two scores out."""

    def __init__(self, path):
        with open(path) as f:
            spec = json.load(f)
        if spec.get("kind") != "face-head" or tuple(spec["outputs"]) != OUTPUTS:
            raise ValueError(f"{path}: not a face network with {OUTPUTS}")
        self.names, self.clip = spec["names"], spec["clip"]
        self.mean, self.std = np.array(spec["mean"]), np.array(spec["std"])
        self.params = [np.array(p) for p in spec["params"]]

    def __call__(self, numbers):
        x = np.array([numbers[n] for n in self.names])
        x = np.clip((x - self.mean) / self.std, -self.clip, self.clip)
        hidden = np.maximum(x @ self.params[0] + self.params[1], 0)
        return 1 / (1 + np.exp(-np.clip(hidden @ self.params[2] + self.params[3], -30, 30)))


class Landmarker:
    """MediaPipe Face Landmarker: per face its expression scores by name, with yaw, pitch and roll."""

    def __init__(self, task, matrices):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.matrices = mp, matrices
        self.net = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=task), num_faces=MAX_FACES, output_face_blendshapes=True,
            output_facial_transformation_matrixes=matrices))

    def __call__(self, rgb):
        result = self.net.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        faces = [{shape.category_name: shape.score for shape in face} for face in result.face_blendshapes]
        if self.matrices:
            for face, matrix in zip(faces, result.facial_transformation_matrixes):
                face.update(zip(("yaw", "pitch", "roll"), pose(matrix)))
        return faces

    def close(self):
        self.net.close()


class Smile:
    def __init__(self, task):
        self.find = Landmarker(task, matrices=False)
        self.close = self.find.close

    def __call__(self, rgb):
        smiles = [(f["mouthSmileLeft"] + f["mouthSmileRight"]) / 2 for f in self.find(rgb)]
        return {"laugh": float(max(smiles))} if smiles else None


class MediaPipeNetwork:
    def __init__(self, task, network):
        self.network = Network(network)
        self.find = Landmarker(task, matrices=True)
        self.close = self.find.close

    def __call__(self, rgb):
        return strongest([self.network(face) for face in self.find(rgb)])


class ConvNext:
    """YuNet finds the faces; the ONNX file takes uint8 crops and gives their scores.

    ``device``: ``auto`` uses CUDA when onnxruntime can, ``cuda`` refuses to start on the CPU, ``cpu`` never tries.
    onnxruntime falls back to the CPU without an error when it cannot load CUDA or cuDNN, so the worker says which
    provider it got, and ``cuda`` checks it: the V1 image once ran ConvNeXt on the CPU of its GPU host unnoticed.
    """

    def __init__(self, yunet, convnext, device="auto", threads=2):
        import cv2
        import onnxruntime as ort

        if device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"face device {device!r}: use auto, cuda or cpu")
        cv2.setNumThreads(threads)
        self.cv2 = cv2
        self.net = cv2.FaceDetectorYN.create(yunet, "", (WIDTH, HEIGHT), 0.6, 0.3, 50)
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        wanted = ("CPUExecutionProvider",) if device == "cpu" else ("CUDAExecutionProvider", "CPUExecutionProvider")
        providers = [p for p in wanted if p in ort.get_available_providers()]
        if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA and cuDNN from the nvidia-* wheels of onnxruntime-gpu[cuda,cudnn]
        self.run = ort.InferenceSession(convnext, options, providers=providers)
        self.providers = list(getattr(self.run, "get_providers", lambda: providers)())
        print(f"convnext providers: {', '.join(self.providers)}", file=sys.stderr, flush=True)
        if device == "cuda" and "CUDAExecutionProvider" not in self.providers:
            raise RuntimeError("ConvNeXt is not on the GPU: install onnxruntime-gpu[cuda,cudnn] "
                               "(server/requirements-face-convnext-gpu.txt)")
        self.run.run(None, {"faces": np.zeros((1, CROP, CROP, 3), np.uint8)})  # a bad file fails here

    def __call__(self, rgb):
        cv2 = self.cv2
        _, found = self.net.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        found = [] if found is None else sorted(found, key=lambda f: -f[14])[:MAX_FACES]
        if not found:
            return None
        crops = [cv2.warpAffine(rgb, crop_matrix(f[:4], f[4:6], f[6:8]), (CROP, CROP), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE) for f in found]
        return strongest(self.run.run(None, {"faces": np.stack(crops)})[0])

    def close(self):
        pass


def strongest(scores):
    """The highest value of each output over the faces; None without a face."""
    if not len(scores):
        return None
    return {name: float(v) for name, v in zip(OUTPUTS, np.max(np.asarray(scores), axis=0))}


KINDS = {"smile": Smile, "network": MediaPipeNetwork, "convnext": ConvNext}


def serve(model, source, out):
    """Answer every frame on ``source`` with one JSON line until it ends."""
    out.write("ready\n")
    out.flush()
    while len(rgb := source.read(RGB_BYTES)) == RGB_BYTES:
        out.write(json.dumps(model(np.frombuffer(rgb, np.uint8).reshape(HEIGHT, WIDTH, 3))) + "\n")
        out.flush()


def main(argv):
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # what a library prints must not be taken for a result
    model = KINDS[argv[0]](*argv[1:])
    try:
        serve(model, sys.stdin.buffer, out)
    finally:
        model.close()


if __name__ == "__main__":
    main(sys.argv[1:])
