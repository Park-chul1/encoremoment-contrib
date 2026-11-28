#!/usr/bin/env python3
"""EM-11 fine-tuning: YAMNet adapted to the six reactions, measured like the model comparison.

docs/em-11-model-comparison.md (section 7) explains the method and how to run it on Kaggle
(server/tools/kaggle/em11-finetune.ipynb). Both variants start from YAMNet's published weights,
loaded into YAMNet's own Keras code (tensorflow/models, pinned commit):

- ``head``: only YAMNet's last layer (embedding to class scores) is trained;
- ``full``: every layer is trained; the batch-norm statistics stay as published.

A reaction's score is still YAMNet's: the highest score among the reaction's classes
(em11_compare.CLASSES). So a trained model is a drop-in for the server's YAMNet, and before
training it scores exactly like it. FSD50K labels whole clips, so a clip's score for a reaction
is its highest window score, which is also how the detector opens on a window.

The comparison's dev clips are split into folds. Each fold's model trains on the other folds and
on extra FSD50K dev clips the comparison does not use, and scores only its own fold. So every dev
clip is scored by a model that never trained on it, and the levels are chosen from those scores
as for any model. Eval clips are never trained on; they are scored by the average of the fold
models.

Stages (each takes --help):

    code     fetch YAMNet's Keras code (pinned commit, checked) and its published weights
    check    that code with those weights against the TF Hub YAMNet the server runs: same scores
    extra    choose more FSD50K dev clips for training, fetch them from the mirror, convert to 16 kHz
    folds    split the comparison's dev clips into folds: one selection file per fold
    train    train one variant on all folds but one

Scoring is ``em11_compare.py score --model yamnet-ft --code CODE --weights MODEL.h5[,MODEL.h5...]``;
the comparison is ``em11_compare.py analyze`` with ``--bank yamnet-head=...`` and ``--bank yamnet-full=...``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import em11_compare as core  # noqa: E402
import em11_eval as em11  # noqa: E402

FOLDS = 5
NEGATIVES = 3000  # extra dev clips without a reaction label, as training negatives
VARIANTS = ("head", "full")
# YAMNet's Keras code: the last commit that touched it (2025-02-18, "Fix error of not founding
# tf_keras module"). Its weights file has no published digest; `check` proves it is the server's
# YAMNet by comparing scores with the pinned TF Hub model.
CODE = {"repo": "tensorflow/models", "commit": "c14bf9ad91962cf189f9f58db2132c06247fcd53",
        "path": "research/audioset/yamnet",
        "sha256": {"yamnet.py": "7ef3df32b7ecb782490b5a04d7581a23cfcf701dbf476bc4d03deefe22cdb040",
                   "params.py": "925bb1e62461016031f98aea09aeac28975dd516f5747513767de5d1b06b6145",
                   "features.py": "e6cd53f81d072c7c43be4c7fff2b9dd0c5ccc7d64f2fbcfc85b44013d6d2ed5e",
                   "yamnet_class_map.csv": "cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2"}}
WEIGHTS_URL = "https://storage.googleapis.com/audioset/yamnet.h5"
WINDOW = 15_600  # samples in one analysis window (0.975 s): exactly one YAMNet patch
CROP = 10 * em11.RATE  # audio per training clip and step
VAL_MAX = 30 * em11.RATE  # validation clips are scored on up to their first 30 s
HYPER = {"lr": {"head": 1e-3, "full": 5e-5}, "epochs": {"head": 30, "full": 12}, "batch": 32,
         "mix": 0.5, "patience": 4, "val_every": 10, "pos_weight_max": 10.0}
CHECK_MAX_ABS = 0.01  # largest score difference `check` accepts between the Keras and TF Hub YAMNet
RETRY_PAUSE = 60  # seconds before `extra` asks the mirror again for the clips that failed


# ---- choosing clips -------------------------------------------------------------------------

def taken_dev(selection: dict) -> set[str]:
    """Dev clips the comparison uses (the prepared selection and the committed one)."""
    committed = json.loads(core.SELECTION.read_text())
    return set(core.selected_ids(selection, "dev")) | set(core.selected_ids(committed, "dev"))


def extra_selection(dev_labels: dict[str, set[str]], taken: set[str], negatives: int = NEGATIVES,
                    seed: int = core.SEED) -> dict:
    """More FSD50K dev clips for training: every one with a reaction label, and ``negatives`` of
    those without, chosen at random with a fixed seed. Never a clip the comparison uses, and
    never one EM-26 already ran (em11_eval.SEEN_IDS)."""
    free = [f for f in sorted(dev_labels, key=int) if f not in taken and f not in em11.SEEN_IDS]
    positives = [f for f in free if dev_labels[f] & core.REACTION_LABELS]
    rest = [f for f in free if not dev_labels[f] & core.REACTION_LABELS]
    random.Random(f"{seed}-extra").shuffle(rest)
    return {"positives": positives, "negatives": sorted(rest[:negatives], key=int)}


def fold_of(selection: dict, folds: int = FOLDS, seed: int = core.SEED) -> dict[str, int]:
    """Each dev clip's fold ("dev/ID" -> 0..folds-1): every group is shuffled with a fixed seed
    and dealt out in turn, so each fold holds an even share of every group."""
    out = {}
    for group, ids in selection["dev"]["groups"].items():
        order = sorted(ids, key=int)
        random.Random(f"{seed}-fold-{group}").shuffle(order)
        for i, fname in enumerate(order):
            out[f"dev/{fname}"] = i % folds
    return out


def fold_selection(selection: dict, folds: dict[str, int], k: int) -> dict:
    """A selection with fold ``k``'s dev clips only and no eval clips (score --sets dev --selection)."""
    return {"fold": k,
            "eval": {"groups": {g: [] for g in selection["eval"]["groups"]}, core.EVERYDAY: []},
            "dev": {"groups": {g: [f for f in ids if folds[f"dev/{f}"] == k]
                               for g, ids in selection["dev"]["groups"].items()}, core.EVERYDAY: []}}


def target(labels) -> np.ndarray:
    """A clip's labels as one 0/1 entry per reaction (em11_compare.REACTIONS order)."""
    hit = core.reactions_of(labels)
    return np.array([r in hit for r in core.REACTIONS], np.float32)


def split_training(strata: list[str], every: int = HYPER["val_every"]) -> tuple[list[int], list[int]]:
    """Indices of training clips and of inner-validation clips (which choose the epoch): every
    ``every``-th clip of each stratum, in the order given, is held out."""
    seen: Counter = Counter()
    train, val = [], []
    for i, s in enumerate(strata):
        (val if seen[s] % every == every - 1 else train).append(i)
        seen[s] += 1
    return train, val


# ---- audio for training -----------------------------------------------------------------------

def patch_count(samples: int) -> int:
    """YAMNet patches (0.96 s every 0.48 s) that features.py makes from ``samples`` of audio."""
    if samples < WINDOW:
        return 0
    frames = 1 + (samples - 400) // 160
    return 1 + (frames - 96) // 48


def mix(clip: np.ndarray, background: np.ndarray, snr_db: float) -> np.ndarray:
    """``clip`` over ``background`` (looped) at ``snr_db`` reaction-to-playback active level, the
    way em11_eval.mixed_stream makes the eval's playback streams (without its silent lead and tail)."""
    back = np.resize(background.astype(np.float64), len(clip))
    level = em11.active_rms(background)
    gain = em11.active_rms(clip) / level / 10 ** (snr_db / 20) if level else 0.0
    out = back * gain + clip
    peak = np.abs(out).max() if len(out) else 0.0
    if peak > 32_000:  # scale the whole mixture: the ratio stays
        out *= 32_000 / peak
    return out.astype(np.float32)


def batch(clips: list[np.ndarray], rng: np.random.Generator | None, *, crop: int = CROP,
          backgrounds: list[np.ndarray] = (), mix_p: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """int16 clips -> (waves [B, N] in [-1, 1], patches per clip). A clip longer than ``crop`` gives
    a random piece that long (its start with no ``rng``); a shorter one is padded with silence to
    one window. With probability ``mix_p`` a clip plays over a random background at +10 or 0 dB."""
    pieces = []
    for clip in clips:
        if len(clip) > crop:
            start = int(rng.integers(0, len(clip) - crop + 1)) if rng is not None else 0
            clip = clip[start:start + crop]
        x = clip.astype(np.float32)
        if len(backgrounds) and rng is not None and rng.random() < mix_p:
            x = mix(clip, backgrounds[int(rng.integers(len(backgrounds)))], float(rng.choice(em11.SNRS)))
        if len(x) < WINDOW:
            x = np.pad(x, (0, WINDOW - len(x)))
        pieces.append(x)
    waves = np.zeros((len(pieces), max(len(p) for p in pieces)), np.float32)
    for i, p in enumerate(pieces):
        waves[i, :len(p)] = p
    return waves / 32768, np.array([patch_count(len(p)) for p in pieces], np.int32)


def mean_ap(y: np.ndarray, s: np.ndarray) -> tuple[float, dict]:
    """Mean over the reactions with a positive of the average precision (em11_compare_analysis'),
    and each reaction's (None without a positive): what chooses the epoch."""
    import em11_compare_analysis as analysis

    aps = {r: analysis.average_precision(y[:, j], s[:, j]) for j, r in enumerate(core.REACTIONS)}
    aps = {r: None if math.isnan(v) else round(v, 4) for r, v in aps.items()}
    known = [v for v in aps.values() if v is not None]
    return (float(np.mean(known)) if known else 0.0), aps


# ---- TensorFlow and YAMNet's Keras code (only on the machine that trains or scores) ------------

def use_device(device: str) -> None:
    """Call before TensorFlow is imported: it then sees only that GPU (cuda:N), or none (cpu)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = (device.partition(":")[2] or "0") if device.startswith("cuda") else "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def tensorflow(device: str, threads: int | None = None):
    use_device(device)
    import tensorflow as tf

    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    gpus = tf.config.list_physical_devices("GPU")
    if device.startswith("cuda") and not gpus:
        raise SystemExit(f"TensorFlow sees no GPU for {device}")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    return tf


def gpu_name(tf) -> str | None:
    gpus = tf.config.list_physical_devices("GPU")
    return tf.config.experimental.get_device_details(gpus[0]).get("device_name") if gpus else None


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # yamnet.py imports "features" by this name
    spec.loader.exec_module(mod)
    return mod


class Code:
    """YAMNet's Keras code in a folder ``code`` wrote, checked against the pinned digests."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        for name, digest in CODE["sha256"].items():
            got = core.sha256_file(self.folder / name)
            if got != digest:
                raise SystemExit(f"{self.folder / name}: sha256 {got}, expected {digest}")
        self.features = _module("features", self.folder / "features.py")
        self.params = _module("params", self.folder / "params.py").Params()
        self.yamnet = _module("yamnet", self.folder / "yamnet.py")
        with open(self.folder / "yamnet_class_map.csv", newline="") as f:
            self.labels = [row["display_name"] for row in csv.DictReader(f)]
        self.weights = self.folder / "yamnet.h5"


def build_model(code: Code, weights: Path):
    """YAMNet from log-mel patches [N, 96, 64] to (class scores [N, 521], embeddings [N, 1024]),
    with ``weights`` (YAMNet's published file, or one ``train`` saved)."""
    from tf_keras import Model, layers

    p = code.params
    patches = layers.Input(shape=(p.patch_frames, p.patch_bands))
    scores, embeddings = code.yamnet.yamnet(patches, p)
    model = Model(patches, [scores, embeddings])
    model.load_weights(str(weights))
    return model


class Frontend:
    """features.py's log-mel patches, for a batch of waveforms at once."""

    def __init__(self, tf, p):
        self.tf = tf
        self.window = int(round(p.sample_rate * p.stft_window_seconds))
        self.hop = int(round(p.sample_rate * p.stft_hop_seconds))
        self.fft = 2 ** int(np.ceil(np.log(self.window) / np.log(2.0)))
        self.mel = tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=p.mel_bands, num_spectrogram_bins=self.fft // 2 + 1, sample_rate=p.sample_rate,
            lower_edge_hertz=p.mel_min_hz, upper_edge_hertz=p.mel_max_hz)
        self.log_offset = p.log_offset
        rate = p.sample_rate / self.hop
        self.frames, self.step = int(round(rate * p.patch_window_seconds)), int(round(rate * p.patch_hop_seconds))
        self.bands = p.mel_bands

    def __call__(self, waves):
        """[B, N] waveforms in [-1, 1] -> [B, P, 96, 64] patches."""
        tf = self.tf
        magnitude = tf.abs(tf.signal.stft(waves, frame_length=self.window, frame_step=self.hop, fft_length=self.fft))
        log_mel = tf.math.log(tf.tensordot(magnitude, self.mel, axes=1) + self.log_offset)
        return tf.signal.frame(log_mel, self.frames, self.step, axis=-2)


def reaction_columns(labels: list[str]) -> list[list[int]]:
    return [[labels.index(n) for n in core.CLASSES[r]] for r in core.REACTIONS]


class WindowScorer:
    """Class scores [B, 521] for analysis windows [B, 15600] (float, [-1, 1]); with several weight
    files, their average (the fold models on eval clips)."""

    def __init__(self, tf, code: Code, weights: list[Path]):
        self.tf = tf
        self.models = [build_model(code, w) for w in weights]
        front = Frontend(tf, code.params)

        @tf.function(input_signature=[tf.TensorSpec([None, None], tf.float32)])
        def run(waves):
            x = front(waves)
            b, p = tf.shape(x)[0], tf.shape(x)[1]
            flat = tf.reshape(x, [-1, front.frames, front.bands])
            scores = tf.add_n([m(flat, training=False)[0] for m in self.models]) / len(self.models)
            return tf.reduce_max(tf.reshape(scores, [b, p, -1]), axis=1)  # a window is one patch

        self.run = run

    def __call__(self, waves: np.ndarray) -> np.ndarray:
        return self.run(self.tf.constant(waves, self.tf.float32)).numpy()


# ---- stages -----------------------------------------------------------------------------------

def fetch_code(out: Path) -> dict:
    """YAMNet's Keras code at the pinned commit (each file checked) and its published weights."""
    import em11_compare_data as dl

    out = Path(out)
    base = f"https://raw.githubusercontent.com/{CODE['repo']}/{CODE['commit']}/{CODE['path']}"
    for name, digest in CODE["sha256"].items():
        path = dl.download(f"{base}/{name}", out / name, max_bytes=1_000_000)
        got = core.sha256_file(path)
        if got != digest:
            path.unlink()
            raise SystemExit(f"{name}: sha256 {got}, expected {digest}")
    weights = dl.download(WEIGHTS_URL, out / "yamnet.h5", max_bytes=50_000_000)
    info = {"code": CODE, "weights": {"url": WEIGHTS_URL, "sha256": core.sha256_file(weights),
                                      "bytes": weights.stat().st_size}}
    (out / "fetched.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info["weights"]))
    return info


def check_windows(data: Path, count: int) -> list[bytes]:
    """The first ``count`` analysis windows that overlap an eval clip (as ``timing`` picks them)."""
    manifest = json.loads((Path(data) / "manifest.json").read_text())
    clips = core.Clips(Path(data), manifest)
    out: list[bytes] = []
    for s in core.streams(manifest["selection"], ["curated"]):
        n = clips.pcm(s.split, s.fname).size
        out += [w.pcm for w in core.touching(list(core.stream_windows(clips.stream_pcm(s))), n * 1000 // em11.RATE)]
        if len(out) >= count:
            break
    return out[:count]


def check(args) -> dict:
    """YAMNet's Keras code with its published weights against the TF Hub YAMNet the server runs, on
    the CPU: the same class scores for real analysis windows, and the same features."""
    tf = tensorflow("cpu")
    code = Code(args.code)
    from encore_server.models import YamnetModel

    hub = YamnetModel()
    pcms = check_windows(args.data, args.windows)
    waves = np.stack([np.frombuffer(p, "<i2") for p in pcms]).astype(np.float32) / 32768
    ours = WindowScorer(tf, code, [code.weights])(waves)
    theirs = np.stack([hub.class_scores(p) for p in pcms])
    front = Frontend(tf, code.params)
    feature_diff = max(float(np.abs(front(tf.constant(w[None]))[0].numpy()
                                    - code.features.waveform_to_log_mel_spectrogram_patches(tf.constant(w), code.params)[1].numpy()).max())
                       for w in waves[:20])
    cols = reaction_columns(code.labels)
    reactions = lambda s: np.stack([s[:, c].max(axis=1) for c in cols], axis=1)  # noqa: E731
    result = {"windows": len(pcms), "hub_model": hub.name, "hub_sha256_ok": hub.sha256 == core.PINS["yamnet"]["sha256"],
              "labels_equal": code.labels == hub.labels, "scores_max_abs": float(np.abs(ours - theirs).max()),
              "reactions_max_abs": float(np.abs(reactions(ours) - reactions(theirs)).max()),
              "features_max_abs": feature_diff,
              "weights_sha256": core.sha256_file(code.weights), "tensorflow": tf.__version__, "limit": CHECK_MAX_ABS}
    result["passed"] = bool(result["hub_sha256_ok"] and result["labels_equal"] and result["windows"]
                            and result["scores_max_abs"] <= CHECK_MAX_ABS and result["features_max_abs"] <= CHECK_MAX_ABS)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return result


def extra(args) -> dict:
    """Fetch the extra training clips (extra_selection) from the mirror and convert them to 16 kHz,
    into OUT/16k/dev/ID.wav with a manifest em11_compare.Clips can read."""
    import em11_compare_data as dl

    started = time.time()
    data, out = Path(args.data), Path(args.out)
    tmp = Path(args.tmp) if args.tmp else out.parent / "em11-extra-tmp"
    manifest = json.loads((data / "manifest.json").read_text())
    labels_dir = args.labels.expanduser() if args.labels else dl.ground_truth(tmp / "labels")
    dev = em11.read_labels(labels_dir / "dev.csv")
    chosen = extra_selection(dev, taken_dev(manifest["selection"]), args.negatives)
    if args.limit:
        chosen = {k: v[:args.limit] for k, v in chosen.items()}
    wanted = chosen["positives"] + chosen["negatives"]
    print(f"{len(chosen['positives'])} clips with a reaction label, {len(chosen['negatives'])} without", flush=True)

    def fetch(fname):
        key, raw = f"dev/{fname}", None
        try:
            raw = dl.fetch_mirror("dev", fname, tmp / "mirror")
            dst = out / "16k" / "dev" / f"{fname}.wav"
            em11.to_16k(raw, dst)
            return key, {"source": "mirror", "pcm_sha256": dl.pcm_sha256(raw), "sha256_16k": core.sha256_file(dst),
                         "samples": dl.frames(dst)}, None
        except Exception as exc:  # noqa: BLE001 - one bad clip is reported, not fatal
            return key, None, f"{type(exc).__name__}: {exc}"
        finally:
            if raw is not None:
                raw.unlink(missing_ok=True)

    files, failed = {}, {}
    for attempt in range(1 + args.retry):  # a second pass, after a pause, for clips the mirror refused
        todo = [f for f in wanted if f"dev/{f}" not in files]
        if not todo:
            break
        if attempt:
            print(f"retrying {len(todo)} clips in {RETRY_PAUSE} s", flush=True)
            time.sleep(RETRY_PAUSE)
        with ThreadPoolExecutor(args.workers) as pool:
            for n, (key, rec, err) in enumerate(pool.map(fetch, todo), 1):
                if rec:
                    files[key] = rec
                    failed.pop(key, None)
                else:
                    failed[key] = err
                if n % 500 == 0 or n == len(todo):
                    print(f"{n}/{len(todo)} clips ({len(failed)} failed, {time.time() - started:.0f} s)", flush=True)
    labels = {k: sorted(dev[k.split("/")[1]]) for k in files}
    result = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "data_created": manifest["created"],
              "pins": {k: core.PINS[k] for k in ("ground_truth", "mirror")}, "negatives": args.negatives,
              "limit": args.limit, "selection": chosen, "labels": labels, "files": files, "failed": failed,
              "positives": {r: sum(r in core.reactions_of(v) for v in labels.values()) for r in core.REACTIONS},
              "seconds": round(time.time() - started)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("positives", "seconds")} | {"clips": len(files), "failed": len(failed)}))
    return result


def folds(args) -> dict:
    manifest = json.loads((Path(args.data) / "manifest.json").read_text())
    selection = core.chosen(manifest, None, args.selection)
    assigned = fold_of(selection, args.folds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "folds.json").write_text(json.dumps(assigned, indent=1) + "\n")
    for k in range(args.folds):
        (out / f"fold-{k}.json").write_text(core.dumps(fold_selection(selection, assigned, k)))
    counts = Counter(assigned.values())
    print(json.dumps({"folds": args.folds, "clips": [counts[k] for k in range(args.folds)]}))
    return assigned


def load_clips(root: Path, keys: list[str]) -> list[np.ndarray]:
    return [em11.read_pcm(Path(root) / "16k" / f"{k}.wav") for k in keys]


def train(args) -> dict:
    """One variant trained on every fold but ``--fold`` (and the extra clips). The epoch with the
    best mean AP on the inner-validation clips is kept; epoch 0 is YAMNet as published."""
    started = time.time()
    tf = tensorflow(args.device, args.threads)
    import tf_keras

    code = Code(args.code)
    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text())
    selection = core.chosen(manifest, None, args.selection)
    assigned = fold_of(selection, args.folds)
    keys, strata, ys, roots = [], [], [], []
    for group, ids in selection["dev"]["groups"].items():
        for f in ids:
            if assigned[f"dev/{f}"] != args.fold:
                keys.append(f"dev/{f}"), strata.append(group), roots.append(data)
                ys.append(target(manifest["labels"][f"dev/{f}"]))
    extra_info = None
    if args.extra:
        xm = json.loads((Path(args.extra) / "manifest.json").read_text())
        if xm["data_created"] != manifest["created"]:
            raise SystemExit("the extra clips were chosen for other prepared data")
        for key in sorted(xm["files"]):
            y = target(xm["labels"][key])
            keys.append(key), strata.append("extra+" if y.any() else "extra-"), roots.append(Path(args.extra))
            ys.append(y)
        extra_info = {"created": xm["created"], "clips": len(xm["files"]), "positives": xm["positives"]}
    waves = [em11.read_pcm(r / "16k" / f"{k}.wav") for k, r in zip(keys, roots)]
    y_all = np.stack(ys)
    train_i, val_i = split_training(strata, args.val_every)
    backgrounds = [waves[i] for i in train_i if strata[i] in ("speech", "music")]
    pos = y_all[train_i].sum(axis=0)
    pos_weight = np.clip(np.sqrt((len(train_i) - pos) / np.maximum(pos, 1)), 1.0, HYPER["pos_weight_max"]).astype(np.float32)
    print(json.dumps({"variant": args.variant, "fold": args.fold, "train": len(train_i), "val": len(val_i),
                      "backgrounds": len(backgrounds), "positives": dict(zip(core.REACTIONS, pos.astype(int).tolist())),
                      "extra": extra_info}), flush=True)

    model = build_model(code, args.weights or code.weights)
    for layer in model.layers:
        layer.trainable = (isinstance(layer, tf_keras.layers.Dense) if args.variant == "head"
                           else not isinstance(layer, tf_keras.layers.BatchNormalization))
    variables = model.trainable_variables
    lr = HYPER["lr"][args.variant]
    opt = tf_keras.optimizers.Adam(learning_rate=lr)
    opt.build(variables)
    front = Frontend(tf, code.params)
    cols = reaction_columns(code.labels)
    pw = tf.constant(pos_weight)
    wave_spec, count_spec = tf.TensorSpec([None, None], tf.float32), tf.TensorSpec([None], tf.int32)

    def clip_scores(w, counts):
        x = front(w)
        b, p = tf.shape(x)[0], tf.shape(x)[1]
        scores = model(tf.reshape(x, [-1, front.frames, front.bands]), training=False)[0]
        r = tf.stack([tf.reduce_max(tf.gather(scores, c, axis=-1), axis=-1) for c in cols], axis=-1)
        r = tf.reshape(r, [b, p, len(cols)])
        valid = tf.sequence_mask(counts, p)[..., None]
        return tf.reduce_max(tf.where(valid, r, tf.zeros_like(r)), axis=1)

    @tf.function(input_signature=[wave_spec, count_spec, tf.TensorSpec([None, len(cols)], tf.float32)])
    def step(w, counts, y):
        with tf.GradientTape() as tape:
            s = tf.clip_by_value(clip_scores(w, counts), 1e-6, 1 - 1e-6)
            loss = -tf.reduce_mean(pw * y * tf.math.log(s) + (1 - y) * tf.math.log(1 - s))
        opt.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss

    infer = tf.function(clip_scores, input_signature=[wave_spec, count_spec])

    def evaluate():
        if not val_i:
            return 0.0, {}
        scores = []
        for b in range(0, len(val_i), 16):
            w, counts = batch([waves[i] for i in val_i[b:b + 16]], None, crop=VAL_MAX)
            scores.append(infer(w, counts).numpy())
        return mean_ap(y_all[val_i], np.concatenate(scores))

    epochs = args.epochs or HYPER["epochs"][args.variant]
    rng = np.random.default_rng(core.SEED * 100 + args.fold)
    tf.random.set_seed(core.SEED)
    score, aps = evaluate()
    best = {"epoch": 0, "val_map": score, "weights": model.get_weights()}
    history = [{"epoch": 0, "val_map": round(score, 4), "val_ap": aps}]
    print(json.dumps(history[-1]), flush=True)
    for epoch in range(1, epochs + 1):
        t = time.time()
        order = rng.permutation(train_i)
        losses = []
        for b in range(0, len(order), HYPER["batch"]):
            chunk = order[b:b + HYPER["batch"]]
            w, counts = batch([waves[i] for i in chunk], rng, backgrounds=backgrounds, mix_p=HYPER["mix"])
            losses.append(float(step(w, counts, y_all[chunk])))
        score, aps = evaluate()
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4) if losses else None,
                        "val_map": round(score, 4), "val_ap": aps, "seconds": round(time.time() - t)})
        print(json.dumps(history[-1]), flush=True)
        if score > best["val_map"]:
            best = {"epoch": epoch, "val_map": score, "weights": model.get_weights()}
        elif epoch - best["epoch"] >= HYPER["patience"]:
            break
    model.set_weights(best["weights"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".part.h5")  # renamed last: a weights file always has its .json
    model.save_weights(str(part))
    meta = {"variant": args.variant, "fold": args.fold, "folds": args.folds, "best_epoch": best["epoch"],
            "best_val_map": round(best["val_map"], 4), "history": history, "train_clips": len(train_i),
            "val_clips": len(val_i), "train_positives": dict(zip(core.REACTIONS, pos.astype(int).tolist())),
            "pos_weight": pos_weight.round(3).tolist(), "lr": lr, "hyper": HYPER, "extra": extra_info,
            "data_created": manifest["created"], "selection": str(args.selection) if args.selection else None,
            "base_weights_sha256": core.sha256_file(Path(args.weights or code.weights)), "code": CODE["commit"],
            "weights_sha256": core.sha256_file(part), "commit": core.code_commit(), "tensorflow": tf.__version__,
            "gpu": gpu_name(tf), "val_every": args.val_every, "seconds": round(time.time() - started)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    part.replace(out)
    print(json.dumps({k: meta[k] for k in ("variant", "fold", "best_epoch", "best_val_map", "seconds")}))
    return meta


# ---- command line -----------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("code", help="fetch YAMNet's Keras code (pinned, checked) and its published weights")
    c.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("check", help="the Keras YAMNet against the TF Hub YAMNet the server runs (CPU)")
    k.add_argument("--data", type=Path, required=True, help="notebook 1's prepared data")
    k.add_argument("--code", type=Path, required=True, help="the folder `code` wrote")
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--windows", type=int, default=200)
    x = sub.add_parser("extra", help="fetch more FSD50K dev clips for training (not used by the comparison)")
    x.add_argument("--data", type=Path, required=True)
    x.add_argument("--out", type=Path, required=True)
    x.add_argument("--negatives", type=int, default=NEGATIVES, help="clips without a reaction label")
    x.add_argument("--labels", type=Path, help="folder with dev.csv (default: download from Zenodo)")
    x.add_argument("--workers", type=int, default=8)
    x.add_argument("--limit", type=int, help="the first N clips with and without a reaction only (preflight)")
    x.add_argument("--tmp", type=Path)
    x.add_argument("--retry", type=int, default=1, help="passes over the failed clips after the first")
    f = sub.add_parser("folds", help="split the comparison's dev clips into folds")
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--folds", type=int, default=FOLDS)
    f.add_argument("--selection", type=Path, help="a selection file (preflight)")
    t = sub.add_parser("train", help="train one variant on every fold but one")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--code", type=Path, required=True)
    t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--fold", type=int, required=True)
    t.add_argument("--folds", type=int, default=FOLDS)
    t.add_argument("--out", type=Path, required=True, help="the weights file (.h5); its .json is written beside it")
    t.add_argument("--extra", type=Path, help="the folder `extra` wrote")
    t.add_argument("--weights", type=Path, help="starting weights (default: YAMNet's published ones)")
    t.add_argument("--device", default="cuda:0")
    t.add_argument("--threads", type=int)
    t.add_argument("--epochs", type=int, help=f"at most this many (default {HYPER['epochs']})")
    t.add_argument("--selection", type=Path, help="a selection file (preflight)")
    t.add_argument("--val-every", type=int, default=HYPER["val_every"],
                   help="every N-th clip of each group chooses the epoch instead of training (preflight: 2)")
    return ap


COMMANDS = {"code": lambda a: fetch_code(a.out), "check": check, "extra": extra, "folds": folds, "train": train}


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.cmd == "train" and not 0 <= args.fold < args.folds:
        raise SystemExit(f"--fold {args.fold}: use 0..{args.folds - 1}")
    result = COMMANDS[args.cmd](args)
    if args.cmd == "check":
        return 0 if result["passed"] else 1
    if args.cmd == "extra":
        return 0 if result["files"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
