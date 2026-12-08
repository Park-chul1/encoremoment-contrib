"""The model workers (face_worker.py, ast_worker.py, worker.py) without their models' packages.

Their arithmetic must be the tools', which is what was measured: geometry, the small network, YuNet's faces and the
AST with its adapter.
"""

import io
import json
import os
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import em11_compare_models as cm  # noqa: E402
import face_data as fd  # noqa: E402
import face_head as fh  # noqa: E402
from encore_server import ast_worker, audio, face_worker, models, vision, worker  # noqa: E402

# ---- the process ----------------------------------------------------------------------------------------

ECHO = '''
import json, os, sys
out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
print("a library says hello", flush=True)
size = int(sys.argv[1])
out.write("ready\\n"); out.flush()
while len(data := sys.stdin.buffer.read(size)) == size:
    if data[0] == 255:
        sys.exit(3)
    out.write(json.dumps({"laugh": data[0] / 10} if data[0] else None) + "\\n"); out.flush()
'''


@pytest.fixture
def scripted(monkeypatch, tmp_path):
    """Worker scripts come from this folder."""
    monkeypatch.setattr(worker, "__file__", str(tmp_path / "worker.py"))
    return tmp_path


def test_a_worker_answers_every_input_and_what_a_library_prints_is_no_answer(scripted):
    (scripted / "echo.py").write_text(ECHO)
    w = worker.Worker(sys.executable, "echo.py", 4, what="echo")
    try:
        assert w.ready and [w.ask(bytes([i] * 4)) for i in (3, 0, 5)] == [{"laugh": .3}, None, {"laugh": .5}]
        with pytest.raises(RuntimeError, match="echo worker stopped"):
            w.ask(bytes([255] * 4))
        w.process.wait()
        with pytest.raises(RuntimeError, match="echo worker stopped"):  # and it stays that way
            w.ask(bytes(4))
    finally:
        w.close()
    assert not w.ready


def test_a_worker_that_does_not_start_says_so(scripted):
    (scripted / "broken.py").write_text("raise SystemExit('no model')")
    with pytest.raises(RuntimeError, match="broken failed to start"):
        worker.Worker(sys.executable, "broken.py", what="broken")


def test_the_face_model_is_named_by_the_file_that_decides_the_scores(scripted):
    (scripted / "face_worker.py").write_text(ECHO.replace("int(sys.argv[1])", str(vision.RGB_BYTES)))
    task, network = scripted / "face.task", scripted / "network.json"
    task.write_bytes(b"task")
    network.write_bytes(b"network")
    for files, options, name in (((task,), {}, "mediapipe-face"), ((task, network), {"kind": "network"}, "mediapipe-network"),
                                 ((task, network), {"kind": "convnext"}, "convnext-face")):
        face = vision.FaceWorker(sys.executable, *files, **options)
        try:
            assert face.name == models.tagged(name, models.sha256_file(files[-1]))
            assert face(bytes([7] * vision.RGB_BYTES)) == {"laugh": .7} and face(bytes(vision.RGB_BYTES)) is None
        finally:
            face.close()


def test_the_ast_model_is_named_by_its_adapter(scripted):
    (scripted / "ast_worker.py").write_text(ECHO.replace("int(sys.argv[1])", str(2 * audio.WINDOW_SAMPLES)))
    adapter = scripted / "ast-lora.safetensors"
    adapter.write_bytes(b"adapter")
    model = models.AstModel(sys.executable, scripted, adapter, "cpu")
    try:
        assert model.name == models.tagged("ast-lora", models.sha256_file(adapter))
        assert model(bytes([4] * 2 * audio.WINDOW_SAMPLES)) == {"laugh": .4}
    finally:
        model.close()


def test_the_worker_scripts_answer_frame_by_frame_and_window_by_window():
    for module, size, shape in ((face_worker, vision.RGB_BYTES, (180, 320, 3)), (ast_worker, 2 * audio.WINDOW_SAMPLES, None)):
        seen, out = [], io.StringIO()
        module.serve(lambda x: seen.append(x) or {"n": len(seen)}, io.BytesIO(bytes(2 * size + 10)), out)
        assert out.getvalue() == 'ready\n{"n": 1}\n{"n": 2}\n'
        assert shape is None or {x.shape for x in seen} == {shape}


@pytest.mark.parametrize("fail_first_batch", [False, True])
def test_gpu_ast_drains_waiting_calls_in_order_and_routes_each_reply(scripted, fail_first_batch):
    (scripted / "ast_worker.py").write_text(f"""
import sys
sys.path.insert(0, {str(Path(ast_worker.__file__).parent)!r})
from ast_worker import serve_batches
class Probe:
    def score_batch(self, windows):
        if {fail_first_batch!r} and len(windows) == 8:
            raise RuntimeError("test failure")
        return [{{"value": w[0]}} for w in windows]
serve_batches(Probe(), sys.stdin.buffer, sys.stdout, int(sys.argv[-1]))
""")
    adapter = scripted / "adapter"
    adapter.write_bytes(b"adapter")
    model = models.AstModel(sys.executable, scripted, adapter, "cuda:0")
    started, resume = threading.Event(), threading.Event()
    sizes = []
    ask = model.ask

    def hold_first(data):
        sizes.append(data[0])
        if len(sizes) == 1:
            started.set()
            assert resume.wait(5)
        return ask(data)

    model.ask = hold_first
    with ThreadPoolExecutor(max_workers=11) as pool:
        try:
            def submit(value):
                return pool.submit(model, bytes([value]) * (2 * audio.WINDOW_SAMPLES))

            first = submit(0)
            assert started.wait(5)  # the lone caller was dispatched immediately
            others = [submit(i) for i in range(1, 11)]
            deadline = monotonic() + 5
            while monotonic() < deadline:
                with model._condition:
                    if len(model._pending) == 10:
                        break
                sleep(.005)
            else:
                pytest.fail("the ten concurrent callers did not reach the busy worker")
            resume.set()
            assert first.result(timeout=5) == {"value": 0}
            failed = 0
            for value, reply in enumerate(others, 1):
                try:
                    assert reply.result(timeout=5) == {"value": value}
                except RuntimeError as exc:
                    assert fail_first_batch and str(exc) == "AST inference failed"
                    failed += 1
            assert failed == (8 if fail_first_batch else 0)
            assert sizes == [1, 8, 2]
        finally:
            resume.set()
            model.close()


def test_the_scripts_sizes_are_the_servers():
    assert (face_worker.WIDTH, face_worker.HEIGHT, face_worker.RGB_BYTES) == (vision.WIDTH, vision.HEIGHT, vision.RGB_BYTES)
    assert ast_worker.WINDOW_SAMPLES == audio.WINDOW_SAMPLES


@pytest.mark.skipif(os.name == "nt", reason="a shell script as the Python")
def test_the_real_scripts_run_as_processes(tmp_path):
    """The scripts themselves, started as the server starts them, with stand-ins for the models' packages that also
    print to the standard output while they load."""
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "cv2.py").write_text("""
import numpy as np
print("cv2 says hello", flush=True)
INTER_LINEAR = BORDER_REPLICATE = COLOR_RGB2BGR = 0
setNumThreads = lambda n: None
cvtColor = lambda rgb, code: rgb
warpAffine = lambda rgb, matrix, size, flags, borderMode: np.zeros((*size, 3), np.uint8)
class FaceDetectorYN:
    @staticmethod
    def create(*args):
        return FaceDetectorYN()
    def detect(self, rgb):
        return 1, (np.ones((2, 15), np.float32) if rgb[0, 0, 0] else None)
""")
    (stubs / "onnxruntime.py").write_text("""
import numpy as np
class SessionOptions: pass
class InferenceSession:
    def __init__(self, path, options, providers): print(path, flush=True)
    def run(self, names, inputs):
        print("running", flush=True)
        return [np.array([[.25, .5], [.75, .125]], np.float32)[:len(inputs["faces"])]]
get_available_providers = lambda: ["CPUExecutionProvider"]
""")
    python = tmp_path / "python"
    python.write_text(f'#!/bin/sh\nPYTHONPATH="{stubs}" exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    (tmp_path / "convnext.onnx").write_bytes(b"model")
    face = vision.FaceWorker(python, "yunet.onnx", tmp_path / "convnext.onnx", kind="convnext")
    try:
        assert face(bytes([1]) * vision.RGB_BYTES) == {"laugh": .75, "startled": .5}
        assert face(bytes(vision.RGB_BYTES)) is None
    finally:
        face.close()
    with pytest.raises(RuntimeError, match="failed to start"):  # no such package there
        vision.FaceWorker(python, tmp_path / "convnext.onnx")

    (stubs / "torch.py").write_text("print('torch says hello', flush=True)\nraise SystemExit('no GPU')\n")
    (tmp_path / "ast-lora.safetensors").write_bytes(b"adapter")
    with pytest.raises(RuntimeError, match="AST failed to start"):
        models.AstModel(python, tmp_path, tmp_path / "ast-lora.safetensors")


# ---- faces ----------------------------------------------------------------------------------------------

def test_the_geometry_is_the_tools():
    rng = np.random.default_rng(1)
    assert (face_worker.CROP, face_worker.MAX_FACES, face_worker.OUTPUTS) == (fd.CROP, fd.MAX_FACES, tuple(fd.OUTPUTS))
    for _ in range(50):
        box, eyes = rng.uniform(0, 200, 4), rng.uniform(0, 200, (2, 2))
        assert np.array_equal(face_worker.crop_matrix(box, *eyes), fd.crop_matrix(box, *eyes))
        matrix = rng.normal(size=(4, 4))
        assert face_worker.pose(matrix) == fd.pose(matrix)


def network(tmp_path, names, seed=3):
    rng = np.random.default_rng(seed)
    n = len(names)
    spec = {"kind": "face-head", "names": names, "outputs": list(fd.OUTPUTS), "clip": fh.CLIP,
            "mean": rng.normal(size=n).tolist(), "std": rng.uniform(.1, 1, n).tolist(),
            "params": [rng.normal(size=(n, fh.HIDDEN)).tolist(), rng.normal(size=fh.HIDDEN).tolist(),
                       rng.normal(size=(fh.HIDDEN, 2)).tolist(), rng.normal(size=2).tolist()]}
    path = tmp_path / "head.json"
    path.write_text(json.dumps(spec))
    return path


NAMES = sorted(["browInnerUp", "jawOpen", "mouthSmileLeft", "mouthSmileRight"]) + ["yaw", "pitch", "roll"]


def test_the_network_is_the_tools(tmp_path):
    path = network(tmp_path, NAMES)
    x = np.random.default_rng(4).normal(size=(40, len(NAMES))) * 3
    ours = face_worker.Network(path)
    theirs = fh.load_head(path, NAMES)(x)
    assert np.allclose([ours(dict(zip(NAMES, row))) for row in x], theirs, atol=1e-12)
    path.write_text(path.read_text().replace('"startled"', '"surprised"'))
    with pytest.raises(ValueError, match="not a face network"):
        face_worker.Network(path)


def landmarks(monkeypatch, faces):
    """MediaPipe finding these faces: (expression scores by name, 4x4 matrix)."""
    options = types.SimpleNamespace(seen=None)

    class Found:
        face_blendshapes = [[types.SimpleNamespace(category_name=n, score=v) for n, v in f.items()] for f, _ in faces]
        facial_transformation_matrixes = [m for _, m in faces]

    class Net:
        def detect(self, image):
            return Found

        def close(self):
            pass

    def create(chosen):
        options.seen = chosen
        return Net()

    space = types.SimpleNamespace
    tasks = types.ModuleType("mediapipe.tasks.python")
    tasks.BaseOptions = space
    tasks.vision = space(FaceLandmarkerOptions=space, FaceLandmarker=space(create_from_options=create))
    mp = types.ModuleType("mediapipe")
    mp.Image, mp.ImageFormat = space, space(SRGB="srgb")
    mp.tasks = types.ModuleType("mediapipe.tasks")
    mp.tasks.python = tasks
    for name, module in (("mediapipe", mp), ("mediapipe.tasks", mp.tasks), ("mediapipe.tasks.python", tasks)):
        monkeypatch.setitem(sys.modules, name, module)
    return options


def test_the_strongest_face_counts_for_each_score(monkeypatch, tmp_path):
    rng = np.random.default_rng(5)
    faces = [(dict(zip(NAMES[:4], rng.uniform(0, 1, 4))), rng.normal(size=(4, 4))) for _ in range(3)]
    options = landmarks(monkeypatch, faces)
    frame = np.zeros((180, 320, 3), np.uint8)
    path = network(tmp_path, NAMES)
    ours = face_worker.MediaPipeNetwork("face.task", path)(frame)
    assert options.seen.output_facial_transformation_matrixes and options.seen.num_faces == fd.MAX_FACES
    x = fd.Landmarker("face.task")(frame)
    each = fh.load_head(path, NAMES)(np.stack(x))
    assert list(ours) == ["laugh", "startled"]
    assert np.allclose(list(ours.values()), each.max(axis=0), atol=1e-6)  # the tools keep the numbers as float32
    smile = face_worker.Smile("face.task")(frame)
    assert smile == {"laugh": max((f["mouthSmileLeft"] + f["mouthSmileRight"]) / 2 for f, _ in faces)}
    assert not options.seen.output_facial_transformation_matrixes
    landmarks(monkeypatch, [])
    assert face_worker.Smile("face.task")(frame) is None
    assert face_worker.MediaPipeNetwork("face.task", path)(frame) is None
    json.dumps(ours)  # plain numbers


def test_convnext_gets_the_crops_the_tools_make(monkeypatch):
    rng = np.random.default_rng(6)
    found = np.concatenate([rng.uniform(10, 120, (6, 14)), rng.uniform(.6, 1, (6, 1))], axis=1).astype(np.float32)
    warped, given = [], []

    class Net:
        def detect(self, bgr):
            return 0, found

    def warp(rgb, matrix, size, flags, borderMode):
        warped.append((matrix, size, flags, borderMode))
        return np.full((*size, 3), len(warped), np.uint8)

    cv2 = types.ModuleType("cv2")
    cv2.INTER_LINEAR, cv2.BORDER_REPLICATE, cv2.COLOR_RGB2BGR = 1, 2, 3
    cv2.setNumThreads, cv2.cvtColor, cv2.warpAffine = lambda n: None, lambda rgb, code: rgb[..., ::-1], warp
    cv2.FaceDetectorYN = types.SimpleNamespace(create=lambda *args: given.append(args) or Net())
    monkeypatch.setitem(sys.modules, "cv2", cv2)

    class Session:
        def __init__(self, path, options, providers):
            self.providers, self.seen = providers, []
            Session.made = self

        def run(self, names, inputs):
            self.seen.append(inputs["faces"])
            n = len(inputs["faces"])
            return [np.stack([np.linspace(.1, .4, n), np.linspace(.9, .6, n)], axis=1).astype(np.float32)]

    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions, ort.InferenceSession = types.SimpleNamespace, Session
    ort.get_available_providers = lambda: ["TensorrtExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    frame = rng.integers(0, 255, (180, 320, 3), np.uint8)
    model = face_worker.ConvNext("yunet.onnx", "convnext.onnx")
    scores = model(frame)
    ours, warped[:] = list(warped), []
    theirs = fd.YuNet("yunet.onnx")(frame)
    assert given[0] == given[1] and len(ours) == len(warped) == fd.MAX_FACES
    assert all(np.array_equal(a[0], b[0]) and a[1:] == b[1:] for a, b in zip(ours, warped))
    assert [c.shape for c in theirs] == [(112, 112, 3)] * 4
    batch = Session.made.seen[-1]
    assert batch.shape == (4, 112, 112, 3) and batch.dtype == np.uint8
    assert scores == pytest.approx({"laugh": .4, "startled": .9})
    assert Session.made.providers == ["CPUExecutionProvider"]
    ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    face_worker.ConvNext("yunet.onnx", "convnext.onnx")
    assert Session.made.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(Net, "detect", lambda self, bgr: (0, None))
    assert model(frame) is None


def test_convnext_says_which_provider_it_got_and_cuda_refuses_the_cpu(monkeypatch, capsys):
    cv2 = types.ModuleType("cv2")
    cv2.setNumThreads = lambda n: None
    cv2.FaceDetectorYN = types.SimpleNamespace(create=lambda *args: object())
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    preloaded = []

    class Session:
        got = ["CPUExecutionProvider"]  # what onnxruntime does when CUDA or cuDNN cannot be loaded

        def __init__(self, path, options, providers):
            self.asked = providers
            Session.made = self

        def get_providers(self):
            return [p for p in self.got if p in self.asked]

        def run(self, names, inputs):
            return [np.zeros((len(inputs["faces"]), 2), np.float32)]

    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions, ort.InferenceSession = types.SimpleNamespace, Session
    ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ort.preload_dlls = lambda: preloaded.append(True)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)

    assert face_worker.ConvNext("yunet.onnx", "convnext.onnx").providers == ["CPUExecutionProvider"]
    assert preloaded and "convnext providers: CPUExecutionProvider" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="not on the GPU"):
        face_worker.ConvNext("yunet.onnx", "convnext.onnx", "cuda")
    Session.got = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert face_worker.ConvNext("yunet.onnx", "convnext.onnx", "cuda").providers == Session.got
    assert face_worker.ConvNext("yunet.onnx", "convnext.onnx", "cpu").providers == ["CPUExecutionProvider"]
    assert Session.made.asked == ["CPUExecutionProvider"]
    with pytest.raises(ValueError):
        face_worker.ConvNext("yunet.onnx", "convnext.onnx", "gpu")


def test_only_convnext_takes_a_face_device(scripted):
    with pytest.raises(ValueError, match="takes no device"):
        vision.FaceWorker(sys.executable, "face.task", kind="smile", device="cuda")


# ---- sound ----------------------------------------------------------------------------------------------

def test_the_ast_is_cut_to_a_second_as_the_tools_do():
    rng = np.random.default_rng(7)
    freq, time_, keep = 12, 101, 9
    pe = rng.normal(size=(1, 2 + freq * time_, 8))
    assert np.array_equal(ast_worker.cut_positions(pe, freq, time_, keep), cm.cut_positions(pe, freq, time_, keep))
    assert [ast_worker.patches(n, 16, 10) for n in (128, 1024, 100)] == [cm._patches(n, 16, 10) for n in (128, 1024, 100)]


def test_the_outputs_are_the_tools_reactions_in_their_order():
    import em11_compare as core

    assert ast_worker.OUTPUTS == core.REACTIONS


class Tensor(np.ndarray):
    """Enough of torch on numpy arrays for the AST's loading."""

    def to(self, *args):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def contiguous(self):
        return self

    @property
    def data(self):
        return self

    def copy_(self, other):
        self[...] = other


def tensor(x):
    return np.asarray(x, float).copy().view(Tensor)


class Linear:
    def __init__(self, inputs, outputs):
        self.weight, self.bias = tensor(np.zeros((outputs, inputs))), tensor(np.zeros(outputs))


@pytest.fixture
def torch(monkeypatch):
    """torch, transformers and safetensors as small stand-ins; the same model for the worker and the tools."""
    from contextlib import nullcontext

    rng = np.random.default_rng(8)
    d, layers, freq, time_ = 6, 2, 12, 101
    t = types.ModuleType("torch")
    t.float32, t.float16 = "fp32", "fp16"
    t.cuda = types.SimpleNamespace(is_available=lambda: False)
    t.nn = types.SimpleNamespace(Parameter=lambda x: x, Linear=Linear)
    t.no_grad = t.inference_mode = nullcontext
    t.cat = lambda parts, axis: np.concatenate(parts, axis).view(Tensor)
    t.sigmoid = lambda x: 1 / (1 + np.exp(-x))
    base = {"pe": rng.normal(size=(1, 2 + freq * time_, d)), "q": rng.normal(size=(layers, 2, d, d))}
    adapter = {f"layer{i}.{n}.{p}": tensor(rng.normal(size=(d, 3) if p == "b" else (3, d)))
               for i in range(layers) for n in ("query", "value") for p in "ab"}
    adapter |= {"head.weight": tensor(rng.normal(size=(6, d))), "head.bias": tensor(rng.normal(size=6))}

    class Model:
        def __init__(self):
            self.config = types.SimpleNamespace(num_mel_bins=128, patch_size=16, frequency_stride=10, time_stride=10,
                                                max_length=1024, num_labels=527, hidden_size=d, id2label={i: str(i) for i in range(527)})
            lin = lambda w: types.SimpleNamespace(weight=tensor(w))  # noqa: E731
            attention = [types.SimpleNamespace(attention=types.SimpleNamespace(attention=types.SimpleNamespace(
                query=lin(base["q"][i, 0]), value=lin(base["q"][i, 1])))) for i in range(layers)]
            self.audio_spectrogram_transformer = types.SimpleNamespace(
                embeddings=types.SimpleNamespace(position_embeddings=tensor(base["pe"])),
                encoder=types.SimpleNamespace(layer=attention))
            self.classifier = types.SimpleNamespace(dense=Linear(d, 527))
            self.moved = None

        def eval(self):
            return self

        def to(self, device):
            self.moved = device
            return self

        def __call__(self, x):
            """Something that depends on every changed weight."""
            h = np.asarray(x).reshape(len(x), -1)[:, :d]
            for layer in self.audio_spectrogram_transformer.encoder.layer:
                a = layer.attention.attention
                h = np.tanh(h @ a.query.weight.T + h @ a.value.weight)
            h = h + self.audio_spectrogram_transformer.embeddings.position_embeddings.mean(axis=(0, 1))
            dense = self.classifier.dense
            return types.SimpleNamespace(logits=(h @ np.asarray(dense.weight).T + dense.bias).view(Tensor))

    made = []

    class Features:
        def __init__(self, frames):
            self.frames = frames

        def __call__(self, waves, sampling_rate, return_tensors):
            assert sampling_rate == 16_000 and len(waves[0]) == 15_600 and abs(waves[0]).max() <= 1
            return {"input_values": tensor([w[:self.frames] * 50 for w in waves])}

    tr = types.ModuleType("transformers")
    tr.ASTForAudioClassification = types.SimpleNamespace(from_pretrained=lambda *a, **k: made.append(Model()) or made[-1])
    tr.ASTFeatureExtractor = types.SimpleNamespace(from_pretrained=lambda w, max_length, **k: Features(max_length))
    tr.utils = types.ModuleType("transformers.utils")
    tr.utils.is_speech_available = lambda: True
    st = types.ModuleType("safetensors")

    class Open:
        def __init__(self, path, framework):
            assert framework == "pt"

        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass

        metadata = staticmethod(lambda: {"frames": "100", "scale": "1.5", "rank": "3"})
        keys = staticmethod(lambda: list(adapter))
        get_tensor = staticmethod(lambda k: adapter[k])

    st.safe_open = Open
    for name, module in (("torch", t), ("transformers", tr), ("transformers.utils", tr.utils), ("safetensors", st)):
        monkeypatch.setitem(sys.modules, name, module)
    t.made = made
    return t


def test_the_ast_is_loaded_and_scores_as_the_tools_do(torch, monkeypatch):
    import em11_ast

    ours = ast_worker.Ast("weights", "ast-lora.safetensors", "auto")
    model = torch.made[-1]
    assert model.moved == "cpu" and model.config.max_length == 100
    assert model.audio_spectrogram_transformer.embeddings.position_embeddings.shape == (1, 2 + 12 * 9, 6)

    theirs = torch.made.append(sys.modules["transformers"].ASTForAudioClassification.from_pretrained()) or torch.made[-1]
    emb = theirs.audio_spectrogram_transformer.embeddings
    emb.position_embeddings = cm.cut_positions(emb.position_embeddings, 12, 101, 9, torch.cat)
    em11_ast.apply_adapter(theirs, torch, Path("ast-lora.safetensors"))
    for a, b in zip(model.audio_spectrogram_transformer.encoder.layer, theirs.audio_spectrogram_transformer.encoder.layer):
        assert np.array_equal(a.attention.attention.query.weight, b.attention.attention.query.weight)
        assert np.array_equal(a.attention.attention.value.weight, b.attention.attention.value.weight)
    assert np.array_equal(model.classifier.dense.weight, theirs.classifier.dense.weight)

    scorer = object.__new__(cm.AstScorer)
    scorer.torch, scorer.device, scorer.half, scorer.model = torch, "cpu", False, theirs
    scorer.features = sys.modules["transformers"].ASTFeatureExtractor.from_pretrained("weights", max_length=100)
    from contextlib import nullcontext
    torch.autocast = lambda **options: nullcontext()
    for seed in range(5):
        pcm = np.random.default_rng(seed).integers(-30_000, 30_000, 15_600).astype("<i2").tobytes()
        assert list(ours(pcm)) == list(ast_worker.OUTPUTS)
        assert np.allclose(list(ours(pcm).values()), scorer([pcm])[0])
    json.dumps(ours(pcm))
    windows = [np.random.default_rng(i).integers(-30_000, 30_000, 15_600).astype("<i2").tobytes()
               for i in range(8)]
    batch = ours.score_batch(windows)
    assert len(batch) == len(windows)
    for row, window in zip(batch, windows):
        assert np.allclose(list(row.values()), list(ours(window).values()))


def test_the_ast_uses_the_gpu_if_there_is_one_and_needs_torchaudio(torch, monkeypatch):
    torch.cuda.is_available = lambda: True
    ast_worker.Ast("weights", "adapter", "auto")
    assert torch.made[-1].moved == "cuda:0"
    ast_worker.Ast("weights", "adapter", "cpu")
    assert torch.made[-1].moved == "cpu"
    sys.modules["transformers.utils"].is_speech_available = lambda: False
    with pytest.raises(RuntimeError, match="torchaudio"):
        ast_worker.Ast("weights", "adapter", "auto")


# ---- the int8 AST ---------------------------------------------------------------------------------------

def test_the_int8_tool_judges_at_the_server_profiles_levels():
    import ast_int8
    from encore_server.profiles import SERVER

    assert ast_int8.LEVELS == SERVER.levels
    assert ast_int8.HOP == audio.HOP_SAMPLES and ast_int8.WINDOW_SAMPLES == audio.WINDOW_SAMPLES


def test_the_int8_ast_is_named_by_its_own_file(scripted):
    (scripted / "ast_worker.py").write_text(ECHO.replace("int(sys.argv[1])", str(2 * audio.WINDOW_SAMPLES)))
    (scripted / "ast-lora.safetensors").write_bytes(b"adapter")
    (scripted / "ast-int8.onnx").write_bytes(b"int8")
    model = models.AstModel(sys.executable, scripted, scripted / "ast-lora.safetensors", "cpu-int8")
    try:
        assert model.name == models.tagged("ast-lora-int8", models.sha256_file(scripted / "ast-int8.onnx"))
    finally:
        model.close()


def test_the_worker_loads_the_int8_file_next_to_the_adapter(monkeypatch):
    made = []
    monkeypatch.setattr(ast_worker, "AstInt8", lambda *a: made.append(("int8", *a)))
    monkeypatch.setattr(ast_worker, "Ast", lambda *a: made.append(("fp32", *a)))
    ast_worker.load("w", "folder/ast-lora.safetensors", "cpu-int8")
    ast_worker.load("w", "folder/ast-lora.safetensors", "cuda:0")
    assert made == [("int8", Path("w"), Path("folder/ast-int8.onnx")),
                    ("fp32", Path("w"), Path("folder/ast-lora.safetensors"), "cuda:0")]


def test_the_int8_comparison_counts_windows_and_changed_decisions():
    import ast_int8

    def model(shift):
        return lambda pcm: {name: (.8 if name == "laughter" else .1) + shift for name in ast_worker.OUTPUTS}

    clip = np.zeros(audio.WINDOW_SAMPLES + 2 * audio.HOP_SAMPLES, "<i2")
    result = ast_int8.compare(model(0), model(.06), [("a.wav", clip), ("short.wav", clip[:100])], ast_int8.LEVELS)
    assert result["windows"] == 4  # three windows, and a short clip padded to one
    assert result["max_diff"] == pytest.approx(.06)
    assert result["decision_flips"]["laughter"] == {"strong": 4, "assisted": 0}  # .8 -> .86 crosses .85
    assert result["decision_flips"]["scream"] == {"strong": 0, "assisted": 0}
