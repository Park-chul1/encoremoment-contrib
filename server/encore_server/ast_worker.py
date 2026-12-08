"""The fine-tuned AST, run by models.AstModel in its own environment: 0.975 s PCM16 windows in, JSON scores out.

Run as a script; it imports nothing from the package. It loads the model as the notebook did that measured it
(server/tools/em11_compare_models.py, em11_ast.py; test_ast_worker.py compares them): the published AST with its
time positions cut to 1 s, the LoRA adapters merged into the weights, one output per reaction.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

WINDOW_SAMPLES = 15_600
RATE = 16_000
OUTPUTS = ("laughter", "scream", "gasp", "cheering", "applause", "shout")
INT8_FILE = "ast-int8.onnx"  # next to the adapter; server/tools/ast_int8.py makes it


def cut_positions(pe, freq, time_, keep, cat=np.concatenate):
    """AST's position embeddings (1, 2 + freq*time, d) cut to the middle ``keep`` time patches."""
    lead, grid = pe[:, :2], pe[:, 2:]
    d = grid.shape[-1]
    start = time_ // 2 - keep // 2
    grid = grid.reshape(1, freq, time_, d)[:, :, start:start + keep, :].reshape(1, freq * keep, d)
    return cat([lead, grid], 1)


def patches(length, patch, stride):
    return (length - patch) // stride + 1


class Ast:
    def __init__(self, weights, adapter, device="auto"):
        """``weights``: the folder of the published model. ``adapter``: ast-lora.safetensors."""
        import torch
        from safetensors import safe_open
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        from transformers.utils import is_speech_available

        if not is_speech_available():
            raise RuntimeError("install torchaudio: without it transformers computes other spectrograms")
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch, self.device = torch, device
        with safe_open(str(adapter), framework="pt") as f:
            meta, tensors = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
        frames = int(meta["frames"])
        model = ASTForAudioClassification.from_pretrained(weights, torch_dtype=torch.float32, local_files_only=True)
        cfg, ast = model.config, model.audio_spectrogram_transformer
        ast.embeddings.position_embeddings = torch.nn.Parameter(cut_positions(
            ast.embeddings.position_embeddings.data, patches(cfg.num_mel_bins, cfg.patch_size, cfg.frequency_stride),
            patches(cfg.max_length, cfg.patch_size, cfg.time_stride), patches(frames, cfg.patch_size, cfg.time_stride),
            torch.cat).contiguous())
        cfg.max_length = frames
        with torch.no_grad():
            for i, layer in enumerate(ast.encoder.layer):
                for name in ("query", "value"):
                    lin = getattr(layer.attention.attention, name)
                    change = float(meta["scale"]) * (tensors[f"layer{i}.{name}.b"] @ tensors[f"layer{i}.{name}.a"])
                    lin.weight += change.to(lin.weight)
            head = torch.nn.Linear(tensors["head.weight"].shape[1], len(OUTPUTS))
            head.weight.copy_(tensors["head.weight"])
            head.bias.copy_(tensors["head.bias"])
        model.classifier.dense = head
        self.model = model.eval().to(device)
        self.features = ASTFeatureExtractor.from_pretrained(weights, max_length=frames, local_files_only=True)
        self(bytes(2 * WINDOW_SAMPLES))  # a wrong file fails here, and the first real window is not slow

    def __call__(self, pcm):
        return self.score_batch([pcm])[0]

    def score_batch(self, windows):
        torch = self.torch
        waves = [np.frombuffer(pcm, "<i2").astype(np.float32) / 32768 for pcm in windows]
        x = self.features(waves, sampling_rate=RATE, return_tensors="pt")["input_values"].to(self.device)
        with torch.inference_mode():
            scores = torch.sigmoid(self.model(x).logits.float()).cpu().numpy()
        return [{name: float(v) for name, v in zip(OUTPUTS, row, strict=True)} for row in scores]


class AstInt8:
    """The same AST exported to ONNX with int8 weights (server/tools/ast_int8.py), on the CPU (``cpu-int8``).

    Same features and outputs as ``Ast``; only the network's arithmetic differs. Its scores move by a few hundredths
    at most, so check a new file against fp32 on real clips (``ast_int8.py compare``) before trusting the levels.
    """

    def __init__(self, weights, model, threads=2):
        import onnxruntime as ort
        from transformers import ASTFeatureExtractor
        from transformers.utils import is_speech_available

        if not is_speech_available():
            raise RuntimeError("install torchaudio: without it transformers computes other spectrograms")
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        self.run = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self.input = self.run.get_inputs()[0].name
        frames = int(self.run.get_inputs()[0].shape[1])
        self.features = ASTFeatureExtractor.from_pretrained(weights, max_length=frames, local_files_only=True)
        self(bytes(2 * WINDOW_SAMPLES))  # a wrong file fails here, and the first real window is not slow

    def __call__(self, pcm):
        wave = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        x = np.asarray(self.features([wave], sampling_rate=RATE, return_tensors="np")["input_values"], np.float32)
        scores = self.run.run(None, {self.input: x})[0][0]
        return {name: float(v) for name, v in zip(OUTPUTS, scores, strict=True)}


def load(weights, adapter, device):
    """``cpu-int8``: the int8 file next to the adapter; anything else: the fp32 AST on that device."""
    if device == "cpu-int8":
        return AstInt8(Path(weights), Path(adapter).with_name(INT8_FILE))
    return Ast(Path(weights), Path(adapter), device)


def serve(model, source, out):
    """Answer every window on ``source`` with one JSON line until it ends."""
    out.write("ready\n")
    out.flush()
    size = 2 * WINDOW_SAMPLES
    while len(pcm := source.read(size)) == size:
        out.write(json.dumps(model(pcm)) + "\n")
        out.flush()


def main(argv):
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # what a library prints must not be taken for a result
    weights, adapter, device, *limit = argv
    model = load(weights, adapter, device)
    if limit and getattr(model, "device", "").startswith("cuda"):
        serve_batches(model, sys.stdin.buffer, out, int(limit[0]))
    else:
        serve(model, sys.stdin.buffer, out)


def serve_batches(model, source, out, limit):
    """Each request is a count byte followed by that many fixed-size windows, in reply order."""
    out.write("ready-batch\n")
    out.flush()
    size = 2 * WINDOW_SAMPLES
    while header := source.read(1):
        count = header[0]
        if not 1 <= count <= limit:
            raise ValueError("invalid AST batch size")
        data = source.read(count * size)
        if len(data) != count * size:
            raise EOFError("incomplete AST batch")
        view = memoryview(data)
        windows = [view[i:i + size] for i in range(0, len(data), size)]
        try:
            result = model.score_batch(windows)
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"AST batch failed: {exc}", file=sys.stderr, flush=True)
            result = {"error": "AST inference failed"}
        out.write(json.dumps(result) + "\n")
        out.flush()


if __name__ == "__main__":
    main(sys.argv[1:])
