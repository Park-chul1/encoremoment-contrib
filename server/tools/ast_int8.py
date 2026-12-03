#!/usr/bin/env python3
"""The fine-tuned AST with int8 weights, for a CPU without a GPU (``--ast-device cpu-int8``).

``export`` builds the AST exactly as ast_worker.py does (published weights, LoRA merged, the 6-way head), writes it
as ONNX and quantizes its linear layers to int8 with onnxruntime's dynamic quantization. ``compare`` scores the same
0.975 s windows with fp32 and int8 and counts the windows whose decision at the server profile's levels changes.

    # in the AST environment plus server/requirements-ast-int8.txt
    python server/tools/ast_int8.py export --models MODELS        # writes MODELS/ast-int8.onnx
    python server/tools/ast_int8.py compare --models MODELS --clips DIR_OF_16K_WAVS --json int8.json

On a 2-thread x86 CPU (2026-12-03) the network took 25.3 ms per window in int8 against 101.9 ms in fp32 (PyTorch),
and the file shrank from 341 MB to 86 MB. Those timings used the AST's architecture with random weights; the team's
weights take the same time, but only ``compare`` on real clips says whether int8 changes any event.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import wave
from pathlib import Path

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from encore_server import ast_worker  # noqa: E402
from encore_server.ast_worker import INT8_FILE, OUTPUTS, RATE, WINDOW_SAMPLES  # noqa: E402

HOP = 7_680  # the server's 0.48 s hop (encore_server/audio.py)
# profiles.SERVER.levels (reaction -> sound alone, sound with a face). Copied because the AST environment has no
# jsonschema for the server package; test_model_workers.py keeps the two equal.
LEVELS = {"laughter": (.85, .6), "scream": (.7, .35), "gasp": (.7, .5), "cheering": (.7, .45), "applause": (.925, .85)}


def export(weights: Path, adapter: Path, out: Path) -> Path:
    """Write ``out``: the AST as ``Ast`` builds it, sigmoid scores out, int8 weights in every linear layer."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32 = ast_worker.Ast(weights, adapter, "cpu")

    class Scores(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_values):
            return torch.sigmoid(self.model(input_values).logits.float())

    x = fp32.features([np.zeros(WINDOW_SAMPLES, np.float32)], sampling_rate=RATE, return_tensors="pt")["input_values"]
    plain = out.with_name(out.stem + ".fp32.onnx")
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(Scores(fp32.model).eval(), (x,), str(plain), input_names=["input_values"], output_names=["scores"],
                      dynamic_axes={"input_values": {0: "batch"}, "scores": {0: "batch"}}, opset_version=17, **options)
    try:
        quantize_dynamic(str(plain), str(out), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"])  # the linear layers; ConvInteger has no CPU kernel
    finally:
        plain.unlink(missing_ok=True)
        Path(str(plain) + ".data").unlink(missing_ok=True)
    return out


def windows(pcm: np.ndarray):
    """The server's windows over one clip: 0.975 s every 0.48 s (a shorter clip is padded to one window)."""
    if len(pcm) < WINDOW_SAMPLES:
        pcm = np.concatenate([pcm, np.zeros(WINDOW_SAMPLES - len(pcm), pcm.dtype)])
    for start in range(0, len(pcm) - WINDOW_SAMPLES + 1, HOP):
        yield pcm[start:start + WINDOW_SAMPLES]


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getframerate() != RATE or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16 kHz mono PCM16")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def compare(fp32, int8, clips, levels) -> dict:
    """Scores of both models on every window; ``levels``: reaction -> (strong, assisted) as in profiles.SERVER."""
    diffs, flips, count = [], {r: {"strong": 0, "assisted": 0} for r in levels}, 0
    per_clip = []
    for name, pcm in clips:
        worst = 0.0
        for window in windows(pcm):
            a, b = fp32(window.tobytes()), int8(window.tobytes())
            d = max(abs(a[k] - b[k]) for k in OUTPUTS)
            diffs.append(d)
            worst = max(worst, d)
            count += 1
            for reaction, (strong, assisted) in levels.items():
                flips[reaction]["strong"] += (a[reaction] >= strong) != (b[reaction] >= strong)
                flips[reaction]["assisted"] += (a[reaction] >= assisted) != (b[reaction] >= assisted)
        per_clip.append({"clip": name, "max_diff": round(worst, 4)})
    diffs = np.asarray(diffs) if diffs else np.zeros(1)
    return {"windows": count, "max_diff": float(diffs.max()), "mean_diff": float(diffs.mean()),
            "p99_diff": float(np.percentile(diffs, 99)), "decision_flips": flips,
            "worst_clips": sorted(per_clip, key=lambda c: -c["max_diff"])[:10]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export", help=f"write MODELS/{INT8_FILE}")
    e.add_argument("--models", type=Path, required=True, help="the server model folder (ast/, ast-lora.safetensors)")
    c = sub.add_parser("compare", help="fp32 against int8 on 16 kHz mono WAV clips")
    c.add_argument("--models", type=Path, required=True)
    c.add_argument("--clips", type=Path, required=True, help="a folder of 16 kHz mono PCM16 WAV files")
    c.add_argument("--json", type=Path, help="write the comparison here")
    args = ap.parse_args(argv)
    weights, adapter = args.models / "ast", args.models / "ast-lora.safetensors"
    if args.command == "export":
        out = export(weights, adapter, args.models / INT8_FILE)
        print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB), sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
        return 0
    fp32 = ast_worker.Ast(weights, adapter, "cpu")
    int8 = ast_worker.AstInt8(weights, args.models / INT8_FILE)
    files = sorted(args.clips.glob("*.wav"))
    if not files:
        ap.error(f"{args.clips}: no .wav files")
    result = compare(fp32, int8, ((f.name, read_wav(f)) for f in files), LEVELS)
    text = json.dumps(result, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
