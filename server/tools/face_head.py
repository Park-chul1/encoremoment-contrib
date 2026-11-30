#!/usr/bin/env python3
"""On-device face model: a small network on what MediaPipe Face Landmarker says about a face.

The Landmarker stays as published. Its 52 expression scores and the head's yaw, pitch and roll (55 numbers) go
through one hidden layer to the two scores of face_data.OUTPUTS. numpy only; the model is a small JSON file with
everything needed to run it, so the device needs no new library. docs/face-models.md explains the method.

    train  train the network (the epoch that does best on validation people is kept)
    score  score the held-out faces with a trained network
    today  the same with what the server reads off the Landmarker today: the smile
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import face_data as fd
import face_eval as fe

HIDDEN = 32
CLIP = 5.0  # standardized numbers are kept within this


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def mirrored(x: np.ndarray, names: list[str]) -> np.ndarray:
    """The numbers of the mirrored face: left and right change places, yaw and roll change sign."""
    swap = {**{n: n.replace("Left", "Right") for n in names if "Left" in n}, **{n: n.replace("Right", "Left") for n in names if "Right" in n}}
    out = x[:, [names.index(swap.get(n, n)) for n in names]].copy()
    for n in ("yaw", "roll"):
        out[:, names.index(n)] *= -1
    return out


def forward(params: list[np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hidden layer's output, logits)."""
    h = np.maximum(x @ params[0] + params[1], 0)
    return h, h @ params[2] + params[3]


def step(params, x, y, known, weights, l2: float) -> tuple[float, list[np.ndarray]]:
    """Loss (binary cross-entropy on soft labels, unknown ones left out) and its gradients."""
    h, z = forward(params, x)
    p = sigmoid(z)
    w = known * (1 + y * (weights - 1))  # a positive counts ``weights`` times
    count = max(known.sum(), 1.0)
    loss = float(-(w * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))).sum() / count)
    dz = w * (p - y) / count
    dh = (dz @ params[2].T) * (h > 0)
    return loss, [x.T @ dh + l2 * params[0], dh.sum(axis=0), h.T @ dz + l2 * params[2], dz.sum(axis=0)]


class Head:
    """A trained network, as its JSON file holds it."""

    def __init__(self, spec: dict):
        self.spec, self.names = spec, spec["names"]
        self.mean, self.std = np.array(spec["mean"]), np.array(spec["std"])
        self.params = [np.array(p) for p in spec["params"]]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.clip((np.asarray(x, float) - self.mean) / self.std, -CLIP, CLIP)
        return sigmoid(forward(self.params, x)[1])


def load_head(path: Path, names: list[str]) -> Head:
    head = Head(json.loads(Path(path).read_text()))
    if head.names != names:
        raise SystemExit(f"{path}: made for other numbers than these")
    return head


def train(args) -> dict:
    started = time.time()
    manifest = json.loads((args.data / "manifest.json").read_text())
    index, of, x = fd.load_faces(args.faces, manifest)
    names, x = index["names"], np.asarray(x, np.float64)
    data, val = fd.Training(index, of, manifest), fe.Items(index, of, manifest, ("val",))
    rng = np.random.default_rng(args.seed)
    own = x[data.faces]
    mean, std = own.mean(axis=0), own.std(axis=0)
    std = np.where(std < 1e-4, 1.0, std)
    both = [np.clip((v - mean) / std, -CLIP, CLIP) for v in (own, mirrored(own, names))]
    held = np.clip((x - mean) / std, -CLIP, CLIP)
    weights = np.array(data.positive_weights())
    n = len(names)
    params = [rng.normal(0, np.sqrt(2 / n), (n, HIDDEN)), np.zeros(HIDDEN), rng.normal(0, np.sqrt(1 / HIDDEN), (HIDDEN, len(fd.OUTPUTS))),
              np.zeros(len(fd.OUTPUTS))]
    m, v, t = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params], 0
    history, best = [], None
    steps = max(1, args.samples // args.batch)
    for epoch in range(1, args.epochs + 1):
        losses = []
        rows, flip = data.draw(rng, args.samples), rng.random(args.samples * 2) < .5
        for k in range(steps):
            pick = rows[k * args.batch:(k + 1) * args.batch]
            if not len(pick):
                break
            bx = np.where(flip[k * args.batch:k * args.batch + len(pick), None], both[1][pick], both[0][pick])
            loss, grads = step(params, bx, data.y[pick], data.known[pick], weights, args.l2)
            losses.append(loss)
            t += 1
            rate = args.lr * .5 * (1 + np.cos(np.pi * t / (steps * args.epochs)))
            for i, g in enumerate(grads):
                m[i] = .9 * m[i] + .1 * g
                v[i] = .999 * v[i] + .001 * g * g
                params[i] = params[i] - rate * (m[i] / (1 - .9 ** t)) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8)
        score = val.mean_ap(sigmoid(forward(params, held)[1]))
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 5), "val_map": round(score, 5)})
        if best is None or score > best[0]:
            best = score, epoch, [p.copy() for p in params]
        if epoch % 10 == 0 or epoch == args.epochs:
            print(json.dumps(history[-1]), flush=True)
    score, epoch, params = best
    spec = {"kind": "face-head", "outputs": list(fd.OUTPUTS), "names": names, "clip": CLIP,
            "mean": [float(f"{a:.7g}") for a in mean], "std": [float(f"{a:.7g}") for a in std],
            "params": [np.vectorize(lambda a: float(f"{a:.7g}"))(p).tolist() for p in params],
            "about": "x = clip((numbers - mean) / std, -clip, clip); h = relu(x @ params[0] + params[1]); scores = sigmoid(h @ params[2] + params[3])",
            "best_epoch": epoch, "best_val_map": round(score, 5), "parameters": int(sum(p.size for p in params)), "train": data.counts(),
            "positive_weights": weights.round(3).tolist(), "shares": data.shares, "landmarker_sha256": index["model_sha256"],
            "data_digest": manifest["digest"], "limit": manifest["limit"], "samples": args.samples, "epochs": args.epochs, "seed": args.seed,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - started), "history": history}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec) + "\n")
    off = np.abs(load_head(args.out, names)(x) - sigmoid(forward(params, held)[1])).max()
    if off > 1e-4:
        raise SystemExit(f"{args.out}: the saved network's scores differ by {off}")
    print(json.dumps({k: spec[k] for k in ("best_epoch", "best_val_map", "parameters", "train", "seconds")}))
    return spec


def score(args) -> dict:
    manifest = json.loads((args.data / "manifest.json").read_text())
    index, of, x = fd.load_faces(args.faces, manifest)
    if index["detector"] != "mediapipe":
        raise SystemExit(f"{args.faces}: not MediaPipe's numbers")
    about = {"faces": index["faces"], "landmarker_sha256": index["model_sha256"], "found": index["found"]}
    if args.cmd == "today":
        scores = fd.today(np.asarray(x), index["names"])
    else:
        scores = load_head(args.model, index["names"])(x)
        about["model_sha256"] = fd.sha256_file(args.model)
    return fe.write_items(fe.TODAY if args.cmd == "today" else args.name, fe.Items(index, of, manifest), scores, args.out, **about)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the network")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--samples", type=int, default=60_000, help="faces per epoch")
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--l2", type=float, default=1e-4)
    t.add_argument("--seed", type=int, default=fd.SEED)
    s = sub.add_parser("score", help="score the held-out faces")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--name", default="mediapipe-head")
    d = sub.add_parser("today", help="the smile the server reads today")
    for p in (s, d):
        p.add_argument("--out", type=Path, required=True, help="items file to write")
    for p in (t, s, d):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--faces", type=Path, required=True, help="a faces run with MediaPipe")
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    (train if args.cmd == "train" else score)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
