#!/usr/bin/env python3
"""Server face model: ConvNeXt-Tiny on the face crops that YuNet finds.

ConvNeXt-Tiny (pretrained on ImageNet-22k and -1k, Apache-2.0) with a new output layer for the two scores of
face_data.OUTPUTS. Every layer is trained, the early ones slower. The result is an ONNX file that takes the crops as
they are (uint8 RGB) and gives the scores. docs/face-models.md explains the method.

    train   train it (the epoch that does best on validation people is kept)
    score   score the held-out crops
    export  write the ONNX file and check it against PyTorch
    timing  how long one and four faces take, and YuNet, against what the server waits (FACE_GRACE_S)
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

MODEL = "convnext_tiny.fb_in22k_ft_in1k"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LAYER_DECAY = 0.75  # each stage further from the output learns this much slower
WAIT_MS = 80  # the server's FACE_GRACE_S


def build(outputs: int = len(fd.OUTPUTS), drop_path: float = 0.0):
    import timm

    return timm.create_model(MODEL, pretrained=False, num_classes=outputs, drop_path_rate=drop_path)


def pretrained(weights: Path, drop_path: float):
    """ConvNeXt-Tiny as published, with a new output layer."""
    from safetensors.torch import load_file

    if fd.sha256_file(weights) != fd.PINS["convnext"]["sha256"]:
        raise SystemExit(f"{weights}: not the pinned weights")
    model = build(drop_path=drop_path)
    state = {k: v for k, v in load_file(str(weights)).items() if not k.startswith("head.fc.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if sorted(missing) != ["head.fc.bias", "head.fc.weight"] or unexpected:
        raise SystemExit(f"{weights}: missing {missing}, unexpected {unexpected}")
    return model


def load_model(path: Path):
    from safetensors.torch import load_file

    model = build()
    model.load_state_dict(load_file(str(path)))
    return model.eval()


def depth(name: str) -> int:
    """How far from the output a weight is: 0 for the new layer, 5 for the stem."""
    if name.startswith("stem."):
        return 5
    if name.startswith("stages."):
        return 4 - int(name.split(".")[1])
    return 0


def groups(model, lr: float, wd: float) -> list[dict]:
    found: dict = {}
    for name, p in model.named_parameters():
        decay = wd if p.ndim > 1 else 0.0
        found.setdefault((depth(name), decay), []).append(p)
    return [{"params": ps, "lr": lr * LAYER_DECAY ** d, "peak": lr * LAYER_DECAY ** d, "weight_decay": w} for (d, w), ps in sorted(found.items())]


def normalized(crops):
    """uint8 [n, side, side, 3] -> what ConvNeXt takes."""
    import torch

    mean, std = (torch.tensor(v, device=crops.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (crops.permute(0, 3, 1, 2).float() / 255 - mean) / std


def augmented(crops, generator):
    """A batch of uint8 crops as a camera might also have seen them: mirrored, shifted, turned, brighter or darker,
    grey, with a part covered. float [n, 3, side, side], 0-1."""
    import torch
    import torch.nn.functional as F

    x = crops.permute(0, 3, 1, 2).float() / 255
    n, side, device = len(x), x.shape[-1], x.device
    u = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(n, *shape, device=device, generator=generator)  # noqa: E731
    angle, scale = u(-.26, .26), u(.85, 1.15)
    flip = torch.where(u(0, 1) < .5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([cos * flip, -sin, u(-.15, .15)], 1), torch.stack([sin * flip, cos, u(-.15, .15)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    grey = x.mean(dim=1, keepdim=True)
    colour = torch.where(u(0, 1) < .3, 0.0, 1.0).view(n, 1, 1, 1) * u(.6, 1.4, 1, 1, 1)
    x = grey + (x - grey) * colour
    middle = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - middle) * u(.7, 1.3, 1, 1, 1) + middle) * u(.7, 1.3, 1, 1, 1)
    covered = u(0, 1) < .2
    size = (u(.15, .35) * side).long()
    top, left = (u(0, 1) * (side - size)).long(), (u(0, 1) * (side - size)).long()
    line = torch.arange(side, device=device)
    rows = (line[None] >= top[:, None]) & (line[None] < (top + size)[:, None])
    cols = (line[None] >= left[:, None]) & (line[None] < (left + size)[:, None])
    patch = (rows[:, :, None] & cols[:, None, :] & covered[:, None, None])[:, None]
    return torch.where(patch, middle, x).clamp(0, 1)


def loss_of(z, y, known, weights):
    """Binary cross-entropy on soft labels, unknown ones left out; a positive counts ``weights`` times."""
    import torch.nn.functional as F

    w = known * (1 + y * (weights - 1))
    return (w * F.binary_cross_entropy_with_logits(z, y, reduction="none")).sum() / known.sum().clamp(min=1)


def scores_of(model, crops, device: str, batch: int = 256) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.inference_mode():
        for k in range(0, len(crops), batch):
            x = normalized(torch.from_numpy(np.array(crops[k:k + batch])).to(device))
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
                z = model(x)
            out.append(torch.sigmoid(z.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(fd.OUTPUTS)), np.float32)


def held_rows(items: fe.Items) -> np.ndarray:
    return np.where(items.face_row >= 0)[0]


def all_scores(model, x, items: fe.Items, device: str) -> np.ndarray:
    """Scores of the held-out faces at their places among all faces (the others are 0 and not used)."""
    rows = held_rows(items)
    out = np.zeros((len(x), len(fd.OUTPUTS)), np.float32)
    out[rows] = scores_of(model, x[rows], device)
    return out


def train(args) -> dict:
    import math

    import torch
    from safetensors.torch import save_file

    started = time.time()
    torch.manual_seed(args.seed)
    manifest = json.loads((args.data / "manifest.json").read_text())
    index, of, x = fd.load_faces(args.faces, manifest)
    data, val = fd.Training(index, of, manifest), fe.Items(index, of, manifest, ("val",))
    print(json.dumps(data.counts()), flush=True)
    own = np.asarray(x[data.faces])  # in memory: a few GB
    rows = held_rows(val)
    held = np.asarray(x[rows])

    def validate() -> float:
        got = np.zeros((len(x), len(fd.OUTPUTS)), np.float32)
        got[rows] = scores_of(model, held, args.device)
        return val.mean_ap(got)

    model = pretrained(args.weights, args.drop_path).to(args.device)
    weights = torch.tensor(data.positive_weights(), device=args.device)
    opt = torch.optim.AdamW(groups(model, args.lr, args.wd), betas=(.9, .999))
    cuda = args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    mean, std = (torch.tensor(v, device=args.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    rng = np.random.default_rng(args.seed)
    steps = max(1, args.samples // args.batch)
    total, warm, t = steps * args.epochs, max(1, steps // 2), 0
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order, losses = data.draw(rng, args.samples), []
        for k in range(steps):
            pick = order[k * args.batch:(k + 1) * args.batch]
            if not len(pick):
                break
            t += 1
            part = min(1.0, t / warm) * (.02 + .98 * .5 * (1 + math.cos(math.pi * t / total)))
            for g in opt.param_groups:
                g["lr"] = g["peak"] * part
            crops = (augmented(torch.from_numpy(own[pick]).to(args.device), generator) - mean) / std
            y, known = (torch.from_numpy(a[pick]).to(args.device) for a in (data.y, data.known))
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                z = model(crops)
            loss = loss_of(z.float(), y, known, weights)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach())
        mean_loss = float(torch.stack(losses).mean())
        if not math.isfinite(mean_loss):
            raise SystemExit(f"epoch {epoch}: the loss is {mean_loss}")
        score = validate()
        history.append({"epoch": epoch, "loss": round(mean_loss, 5), "val_map": round(score, 5), "seconds": round(time.time() - started)})
        print(json.dumps(history[-1]), flush=True)
        if best is None or score > best[0]:
            best = score, epoch, {k: v.detach().cpu().clone().contiguous() for k, v in model.state_dict().items()}
    score, epoch, state = best
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(args.out))
    off = float(np.abs(scores_of(load_model(args.out).to(args.device), held[:256], args.device)
                       - scores_of(_with(model, state), held[:256], args.device)).max()) if len(held) else 0.0
    if off > 1e-3:
        raise SystemExit(f"{args.out}: the saved model's scores differ by {off}")
    meta = {"kind": "face-convnext", "model": MODEL, "pretrained": fd.PINS["convnext"], "weights_sha256": fd.sha256_file(args.out),
            "outputs": list(fd.OUTPUTS), "crop": fd.CROP, "best_epoch": epoch, "best_val_map": round(score, 5), "train": data.counts(),
            "positive_weights": [round(float(w), 3) for w in weights], "shares": data.shares, "detector_sha256": index["model_sha256"],
            "data_digest": manifest["digest"], "limit": manifest["limit"], "samples": args.samples, "epochs": args.epochs, "batch": args.batch,
            "lr": args.lr, "seed": args.seed, "parameters": int(sum(p.numel() for p in model.parameters())), "reload_difference": off,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - started), "history": history}
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("best_epoch", "best_val_map", "train", "reload_difference", "seconds")}))
    return meta


def _with(model, state):
    model.load_state_dict(state)
    return model


def score(args) -> dict:
    manifest = json.loads((args.data / "manifest.json").read_text())
    index, of, x = fd.load_faces(args.faces, manifest)
    items = fe.Items(index, of, manifest)
    started = time.time()
    scores = all_scores(load_model(args.model).to(args.device), x, items, args.device)
    return fe.write_items(args.name, items, scores, args.out, faces=len(held_rows(items)), detector_sha256=index["model_sha256"], found=index["found"],
                          model_sha256=fd.sha256_file(args.model), seconds=round(time.time() - started, 1))


def wrapped(model):
    """The model with everything around it: uint8 crops [n, side, side, 3] in, scores [n, 2] out."""
    import torch

    class Scores(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

        def forward(self, faces):
            return torch.sigmoid(self.model((faces.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std))

    return Scores().eval()


def session(path: Path, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def export(args) -> dict:
    """The ONNX file, checked: on real crops it must give PyTorch's scores, also for another number of faces."""
    import torch

    manifest = json.loads((args.data / "manifest.json").read_text())
    _, _, x = fd.load_faces(args.faces, manifest)
    sample = np.array(x[np.unique(np.linspace(0, len(x) - 1, 64).astype(int))])
    model = wrapped(load_model(args.model))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (torch.from_numpy(sample[:2]),), str(args.out), input_names=["faces"], output_names=["scores"],
                      dynamic_axes={"faces": {0: "n"}, "scores": {0: "n"}}, opset_version=17)
    run = session(args.out, 2)
    with torch.inference_mode():
        want = model(torch.from_numpy(sample)).numpy()
    got = np.concatenate([run.run(None, {"faces": sample[k:k + 4]})[0] for k in range(0, len(sample), 4)])
    off = float(np.abs(want - got).max())
    if off > 1e-3:
        raise SystemExit(f"{args.out}: differs from PyTorch by {off}")
    result = {"onnx": args.out.name, "sha256": fd.sha256_file(args.out), "bytes": args.out.stat().st_size, "model_sha256": fd.sha256_file(args.model),
              "opset": 17, "input": f"faces uint8 [n, {fd.CROP}, {fd.CROP}, 3] RGB", "output": "scores [n, 2]: " + ", ".join(fd.OUTPUTS),
              "largest_difference": off, "checked_faces": len(sample), "detector": fd.PINS["yunet"], "crop": "face_data.crop_matrix, margin 1.3"}
    args.out.with_suffix(".onnx.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return result


def _ms(run, repeats: int) -> dict:
    for _ in range(3):
        run()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        run()
        times.append(1000 * (time.perf_counter() - t))
    return {"median_ms": round(float(np.median(times)), 1), "p95_ms": round(float(np.percentile(times, 95)), 1)}


def timing(args) -> dict:
    """On this computer's CPU (``--threads``): YuNet on a frame, the ONNX file on one and four faces; on a GPU the
    PyTorch model. ``within`` says whether YuNet and the faces fit into what the server waits, at the 95th percentile."""
    import cv2
    import torch

    manifest = json.loads((args.data / "manifest.json").read_text())
    _, _, x = fd.load_faces(args.faces, manifest)
    crops = np.array(x[:fd.MAX_FACES])
    crops = np.concatenate([crops] * fd.MAX_FACES)[:fd.MAX_FACES]
    frame = cv2.resize(crops[0], (fd.WIDTH, fd.HEIGHT))
    find = fd.YuNet(args.detector)
    cv2.setNumThreads(args.threads)
    run = session(args.onnx, args.threads)
    result = {"threads": args.threads, "wait_ms": WAIT_MS, "yunet": _ms(lambda: find(frame), args.repeats)}
    for n in (1, fd.MAX_FACES):
        result[f"cpu_{n}"] = _ms(lambda: run.run(None, {"faces": crops[:n]}), args.repeats)
        result[f"within_{n}"] = result["yunet"]["p95_ms"] + result[f"cpu_{n}"]["p95_ms"] <= WAIT_MS
    if torch.cuda.is_available():
        model = load_model(args.model).to("cuda:0")
        for n in (1, fd.MAX_FACES):
            result[f"gpu_{n}"] = _ms(lambda: scores_of(model, crops[:n], "cuda:0"), args.repeats)
        result["gpu"] = torch.cuda.get_device_name(0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))
    return result


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train the model")
    t.add_argument("--weights", type=Path, required=True, help="the pinned ConvNeXt weights")
    t.add_argument("--out", type=Path, required=True, help=".safetensors to write (and .json beside it)")
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--samples", type=int, default=60_000, help="faces per epoch")
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--wd", type=float, default=0.05)
    t.add_argument("--drop-path", type=float, default=0.1)
    t.add_argument("--seed", type=int, default=fd.SEED)
    s = sub.add_parser("score", help="score the held-out crops")
    s.add_argument("--name", default="convnext")
    s.add_argument("--out", type=Path, required=True, help="items file to write")
    e = sub.add_parser("export", help="write and check the ONNX file")
    e.add_argument("--out", type=Path, required=True, help=".onnx to write (and .onnx.json beside it)")
    m = sub.add_parser("timing", help="time the parts")
    m.add_argument("--onnx", type=Path, required=True)
    m.add_argument("--detector", type=Path, required=True, help="the YuNet file")
    m.add_argument("--threads", type=int, default=2)
    m.add_argument("--repeats", type=int, default=100)
    m.add_argument("--out", type=Path, required=True)
    for p in (t, s, e, m):
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--faces", type=Path, required=True, help="a faces run with YuNet")
    for p in (s, e, m):
        p.add_argument("--model", type=Path, required=True, help="the trained .safetensors")
    for p in (t, s):
        p.add_argument("--device", default="cuda:0")
    return ap


COMMANDS = {"train": train, "score": score, "export": export, "timing": timing}


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    COMMANDS[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
