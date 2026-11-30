"""EM-11 model comparison, model stages: ``score`` and ``timing`` (see em11_compare.py).

Four variants:

- ``yamnet``: the server's own model (encore_server.models.YamnetModel) on each 0.975 s window,
  on the CPU as in production.
- ``ast-pad10s``: AST on each window, its features padded to the 10.24 s (1024 frames) AST was
  trained on. It behaves as trained, at the full cost of a 10 s input.
- ``ast-cut1s``: AST on each window with 100 frames, its time position embeddings cut to the
  middle 9 patches the way the original AST code adapts the model to short input (Gong et al.,
  github.com/YuanGongND/ast). Much cheaper; it was not retrained for this, so it is measured.
- ``ast-clip``: AST on whole clips in 10.24 s pieces, the highest score of the pieces. It shows
  what AST does with the context it was trained on; there are no windows, so no server path.

AST comes from Hugging Face transformers with the pinned weights (em11_compare.PINS). Scores are
the sigmoid of its 527 AudioSet logits; YAMNet's are its own 521 class scores.

``yamnet-ft`` is YAMNet fine-tuned by em11_finetune.py: YAMNet's Keras code with the weights that
``train`` saved, on a GPU or CPU. With several weight files it scores their average.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import em11_compare as core

CLIP_SAMPLES = core.AST_SAMPLES  # 10.24 s at 16 kHz: one AST input
FBANK_MIN = 400  # one 25 ms Kaldi frame at 16 kHz: the shortest audio AST's features accept


def clip_pieces(n: int, size: int = CLIP_SAMPLES) -> list[tuple[int, int]]:
    """(start, end) of the AST inputs that cover an n-sample clip. A clip up to 10.24 s is one piece.
    A longer one is cut into 10.24 s pieces from the start, and the last piece is the clip's final
    10.24 s (it may overlap the one before). No piece is a short leftover: a 127-sample tail once
    stopped a whole run, because AST's features need at least FBANK_MIN samples."""
    if n <= size:
        return [(0, n)]
    return [(s, s + size) for s in [*range(0, n - size, size), n - size]]


def cut_positions(pe, freq: int, time_: int, keep: int, cat=np.concatenate):
    """AST position embeddings (1, 2 + freq*time, d) cut to the middle ``keep`` time patches.

    Patches are numbered frequency-major (index f*time + t), as transformers' ASTPatchEmbeddings
    flattens them. The slice starts where the original AST code's does: time//2 - keep//2.
    Works on numpy arrays and torch tensors (pass torch.cat).
    """
    lead, grid = pe[:, :2], pe[:, 2:]
    d = grid.shape[-1]
    start = time_ // 2 - keep // 2
    grid = grid.reshape(1, freq, time_, d)[:, :, start:start + keep, :].reshape(1, freq * keep, d)
    return cat([lead, grid], 1)


def _patches(length: int, patch: int, stride: int) -> int:
    return (length - patch) // stride + 1


def load_ast(weights, torch, frames: int = 100):
    """The pinned AST with its time position embeddings cut to ``frames`` (the 1 s variant when 100): (model on the
    CPU, class names, digest of its weights). The head is the published one (527 classes)."""
    from transformers import ASTForAudioClassification

    pin = core.PINS["ast"]
    digest = core.sha256_file(Path(weights) / pin["file"])
    if digest != pin["sha256"]:
        raise SystemExit(f"{pin['file']}: sha256 {digest}, expected {pin['sha256']}")
    model = ASTForAudioClassification.from_pretrained(weights, torch_dtype=torch.float32)
    cfg = model.config
    if frames != cfg.max_length:
        emb = model.audio_spectrogram_transformer.embeddings
        freq = _patches(cfg.num_mel_bins, cfg.patch_size, cfg.frequency_stride)
        full_t = _patches(cfg.max_length, cfg.patch_size, cfg.time_stride)
        keep = _patches(frames, cfg.patch_size, cfg.time_stride)
        emb.position_embeddings = torch.nn.Parameter(
            cut_positions(emb.position_embeddings.data, freq, full_t, keep, torch.cat).contiguous())
        cfg.max_length = frames
    return model, [cfg.id2label[i] for i in range(cfg.num_labels)], digest


def environment() -> dict:
    env = {"python": platform.python_version(), "machine": platform.machine(), "cpus": os.cpu_count(),
           "platform": platform.platform()}
    try:
        with open("/proc/cpuinfo") as f:
            env["cpu"] = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), None)
    except OSError:
        pass
    return env


class YamnetScorer:
    kind = "window"

    def __init__(self, weights: Path | None = None, device: str = "cpu", threads: int | None = None):
        if device != "cpu":
            raise SystemExit("yamnet runs on the CPU, as on the server")
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import tensorflow as tf

        if threads:
            tf.config.threading.set_intra_op_parallelism_threads(threads)
            tf.config.threading.set_inter_op_parallelism_threads(1)
        from encore_server.models import YAMNET_CLASSES, YAMNET_HANDLE, YamnetModel

        assert all(core.CLASSES[r] == YAMNET_CLASSES[r] for r in core.PRODUCT), "reaction classes drifted"
        self.model = YamnetModel(handle=str(weights) if weights else YAMNET_HANDLE)
        if self.model.sha256 != core.PINS["yamnet"]["sha256"]:
            raise SystemExit(f"YAMNet weights sha256 {self.model.sha256}, expected {core.PINS['yamnet']['sha256']}")
        self.labels, self.name = self.model.labels, self.model.name
        self.meta = {"model": self.name, "weights_sha256": self.model.sha256, "tensorflow": tf.__version__,
                     "threads": threads}

    def __call__(self, batch: list[bytes]) -> np.ndarray:
        return np.stack([self.model.class_scores(pcm) for pcm in batch])


class KerasYamnetScorer:
    """yamnet-ft: YAMNet's Keras code (em11_finetune.Code) with weights em11_finetune.py saved."""

    kind = "window"

    def __init__(self, weights, code: Path | None, device: str = "cuda:0", threads: int | None = None):
        import em11_finetune as ft

        files = [Path(p) for p in str(weights or "").split(",") if p]
        if not files or code is None:
            raise SystemExit("yamnet-ft needs --code CODE and --weights MODEL.h5[,MODEL.h5...]")
        tf = ft.tensorflow(device, threads)
        found = ft.Code(code)
        self.run = ft.WindowScorer(tf, found, files)
        self.labels = found.labels
        self.name = "yamnet-ft:" + "+".join(f.stem for f in files)
        self.meta = {"model": self.name, "weights": [{"file": f.name, "sha256": core.sha256_file(f)} for f in files],
                     "code": ft.CODE["commit"], "tensorflow": tf.__version__, "device": device,
                     "gpu": ft.gpu_name(tf), "threads": threads}

    def __call__(self, batch: list[bytes]) -> np.ndarray:
        return self.run(np.stack([np.frombuffer(p, "<i2") for p in batch]).astype(np.float32) / 32768)


class AstScorer:
    def __init__(self, variant: str, weights: Path, device: str = "cpu", precision: str = "fp32",
                 threads: int | None = None, adapter: Path | None = None):
        import torch
        import transformers
        from transformers import ASTFeatureExtractor
        from transformers.utils import is_speech_available

        if threads:
            torch.set_num_threads(threads)
        if precision == "fp16" and not device.startswith("cuda"):
            raise SystemExit("half precision needs a CUDA device")
        if variant == "ast-lora" and adapter is None:
            raise SystemExit("ast-lora needs --adapter FILE.safetensors (em11_ast.py train wrote it)")
        pin = core.PINS["ast"]
        self.torch, self.variant, self.device, self.half = torch, variant, device, precision == "fp16"
        self.kind = "clip" if variant == "ast-clip" else "window"
        frames = 100 if variant in ("ast-cut1s", "ast-lora") else 1024
        model, labels, digest = load_ast(weights, torch, frames)
        self.direct = variant == "ast-lora"  # it has one output per reaction, not AudioSet classes
        if self.direct:
            import em11_ast

            em11_ast.apply_adapter(model, torch, adapter)
            labels = list(core.REACTIONS)
        self.model = model.eval().to(device)
        self.features = ASTFeatureExtractor.from_pretrained(weights, max_length=frames)
        self.labels = labels
        self.name = f"{pin['repo']}@{pin['revision'][:12]}:{variant}" + (f":{Path(adapter).stem}" if self.direct else "")
        self.meta = {"model": self.name, "weights_sha256": digest, "frames": frames, "precision": precision,
                     "adapter_sha256": core.sha256_file(adapter) if self.direct else None,
                     "torch": torch.__version__, "transformers": transformers.__version__,
                     "fbank": "torchaudio kaldi" if is_speech_available() else "numpy",
                     "device": device, "threads": threads or torch.get_num_threads(),
                     "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None}
        probe = self([np.zeros(15_600, np.int16).tobytes()])  # fails here, not hours later, if the cut is wrong
        assert probe.shape == (1, len(self.labels)), probe.shape

    def _run(self, waves: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        x = self.features(waves, sampling_rate=16_000, return_tensors="pt")["input_values"].to(self.device)
        dev = "cuda" if self.device.startswith("cuda") else "cpu"
        with torch.inference_mode(), torch.autocast(device_type=dev, dtype=torch.float16, enabled=self.half):
            logits = self.model(x).logits
        return torch.sigmoid(logits.float()).cpu().numpy()

    def __call__(self, batch: list[bytes]) -> np.ndarray:
        return self._run([np.frombuffer(p, "<i2").astype(np.float32) / 32768 for p in batch])

    def clip(self, pcm: np.ndarray, batch: int = 8) -> np.ndarray:
        """Whole clip: 10.24 s pieces (clip_pieces), highest score per class."""
        wave = pcm.astype(np.float32) / 32768
        if len(wave) < FBANK_MIN:
            wave = np.pad(wave, (0, FBANK_MIN - len(wave)))
        pieces = [wave[a:b] for a, b in clip_pieces(len(wave))]
        return np.concatenate([self._run(pieces[i:i + batch]) for i in range(0, len(pieces), batch)]).max(axis=0)


def make_scorer(variant: str, weights, device: str, precision: str, threads: int | None = None, code=None, adapter=None):
    if variant == "yamnet":
        return YamnetScorer(weights, device, threads)
    if variant == "yamnet-ft":
        return KerasYamnetScorer(weights, code, device, threads)
    if weights is None:
        raise SystemExit(f"{variant} needs --weights (the AST snapshot folder)")
    return AstScorer(variant, weights, device, precision, threads, adapter)


def _load(data: Path, limit, selection=None):
    manifest = json.loads((data / "manifest.json").read_text())
    return manifest, core.chosen(manifest, limit, selection), core.Clips(data, manifest)


def verify_inputs(data: Path, manifest: dict, keys) -> None:
    bad = [k for k in keys if core.sha256_file(data / "16k" / f"{k}.wav") != manifest["files"][k]["sha256_16k"]]
    if bad:
        raise SystemExit(f"{len(bad)} 16 kHz files differ from the manifest, e.g. {bad[:3]}")


def score(args) -> dict:
    data = Path(args.data)
    manifest, selection, clips = _load(data, args.limit, getattr(args, "selection", None))
    sets = [s for s in args.sets.split(",") if s]
    unknown = set(sets) - set(core.SETS)
    if unknown:
        raise SystemExit(f"unknown sets {sorted(unknown)}")
    shard_i, shard_n = (int(v) for v in args.shard.split("/"))
    skip = set(core.load_bank(*args.skip)[0]) if args.skip else set()
    scorer = make_scorer(args.model, args.weights, args.device, args.precision, getattr(args, "threads", None),
                         getattr(args, "code", None), getattr(args, "adapter", None))
    streams = core.streams(selection, sets if scorer.kind == "window" else [s for s in sets if s != "mixed"])
    used = sorted({f"{s.split}/{s.fname}" for s in streams} | {f"{s.split}/{s.background}" for s in streams if s.background})
    verify_inputs(data, manifest, used)
    keys, rows, full = [], [], []
    model_s, started = 0.0, time.time()

    def flush(batch_keys, batch_items):
        nonlocal model_s
        t = time.perf_counter()
        vectors = (scorer(batch_items) if scorer.kind == "window"
                   else np.stack([scorer.clip(pcm) for pcm in batch_items]))
        model_s += time.perf_counter() - t
        keys.extend(batch_keys)
        rows.append(vectors if getattr(scorer, "direct", False) else core.reaction_scores(vectors, scorer.labels))
        if args.full:
            full.append(vectors.astype(np.float16))

    pending_k, pending = [], []
    seen: set[str] = set()
    for n, s in enumerate(streams):
        if scorer.kind == "clip":
            if s.condition != "clean":
                continue
            candidates = [(f"{s.split}/{s.fname}", clips.pcm(s.split, s.fname))]
        else:
            candidates = [(core.window_key(w.pcm), w.pcm) for w in core.stream_windows(clips.stream_pcm(s))]
        for key, item in candidates:
            if key in seen or key in skip:
                continue
            seen.add(key)
            part = int(key[-8:], 16) if scorer.kind == "window" else n
            if part % shard_n != shard_i:
                continue
            pending_k.append(key)
            pending.append(item)
            if len(pending) == args.batch:
                flush(pending_k, pending)
                pending_k, pending = [], []
        if args.sample and len(keys) + len(pending) >= args.sample:
            break
        if n % 500 == 0:
            print(f"{n}/{len(streams)} streams, {len(keys)} scored, {time.time() - started:.0f} s", file=sys.stderr, flush=True)
    if pending:
        flush(pending_k, pending)
    meta = {"variant": args.model, "precision": args.precision, "sets": sets, "limit": args.limit, "shard": args.shard,
            "sample": args.sample, "rows": len(keys), "model_seconds": round(model_s, 1),
            "per_second": round(len(keys) / model_s, 1) if model_s else None, "batch": args.batch,
            "wall_seconds": round(time.time() - started), "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_created": manifest["created"], "selection": str(args.selection) if getattr(args, "selection", None) else None,
            "commit": core.code_commit(), "scorer": scorer.meta, "environment": environment(),
            "labels": scorer.labels if args.full else None}
    core.save_bank(Path(args.out), keys, np.concatenate(rows) if rows else np.zeros((0, len(core.REACTIONS))), meta,
                   np.concatenate(full) if full else None)
    print(json.dumps({k: meta[k] for k in ("variant", "rows", "model_seconds", "per_second", "wall_seconds")}))
    return meta


def timing(args) -> dict:
    """Per-window time with batch 1 (what a live server pays per window), after a short warm-up."""
    data = Path(args.data)
    manifest, selection, clips = _load(data, None)
    scorer = make_scorer(args.model, args.weights, args.device, args.precision, args.threads)
    windows = []
    for s in core.streams(selection, ["curated"]):
        for w in core.touching(list(core.stream_windows(clips.stream_pcm(s))), clips.pcm(s.split, s.fname).size * 1000 // 16_000):
            windows.append(w.pcm)
        if len(windows) >= args.windows + 5:
            break
    for pcm in windows[:5]:
        scorer([pcm])
    times = []
    for pcm in windows[5:args.windows + 5]:
        t = time.perf_counter()
        scorer([pcm])
        if args.device.startswith("cuda"):
            scorer.torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    result = {"variant": args.model, "device": args.device, "threads": args.threads, "precision": args.precision,
              "windows": len(times), "median_ms": round(statistics.median(times), 1),
              "p90_ms": round(times[min(len(times) - 1, int(0.9 * len(times)))], 1),
              "commit": core.code_commit(), "scorer": scorer.meta, "environment": environment()}
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("variant", "device", "threads", "median_ms", "p90_ms")}))
    return result


def main(args) -> int:
    (score if args.cmd == "score" else timing)(args)
    return 0
