#!/usr/bin/env python3
"""Face models, shared part: which images train and test the two face models, and what the app's camera would show.

docs/face-models.md explains the method. Two notebooks use this (server/tools/kaggle): em-face-convnext.ipynb
(the server version: YuNet finds faces, ConvNeXt scores them) and em-face-mediapipe.ipynb (the on-device
version: MediaPipe Face Landmarker finds and describes them, a small network scores them). Both give two scores
per face, ``laugh`` (smiling or laughing) and ``startled`` (surprised or scared): a still image cannot tell a
gasp from a scream. They describe what a face shows, not what a person feels.

Every picture is turned into what the server gets, a 320x180 frame (``render``), with a seed of its own. So both
notebooks test on the same frames. In training the person is at a random distance and the light is random; in
validation and test each clip is seen in four conditions.

Stages (each takes --help):

    prepare  fetch RAVDESS and GRID, pick the FER2013 and CelebA pictures; write DATA/manifest.json and the frames
    faces    run a face finder on every rendered frame: crops (YuNet) or MediaPipe's numbers
"""

from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

SEED = 11
WIDTH, HEIGHT = 320, 180  # the frame the app sends (encore_server/vision.py)
FRAME_S = 0.5  # one frame per audio chunk
MAX_FACES = 4  # the server's
CROP = 112  # side of a face crop for ConvNeXt
OUTPUTS = ("laugh", "startled")
CONDITIONS = {"near": (1.0, False), "middle": (0.5, False), "far": (0.28, False), "dim": (0.75, True)}  # size, dark
SPLITS = ("train", "val", "test")

PINS = {
    "ferplus": {"url": "https://raw.githubusercontent.com/microsoft/FERPlus/8ad5426c7b69e86e78afccb42c5f516850f52a28/fer2013new.csv"},
    "yunet": {"url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/"
                     "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
              "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"},
    "landmarker": {"url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                   "sha256_start": "64184e229b263107"},  # what the server's events name (docs/em-26-trigger-check.md)
    "convnext": {"repo": "timm/convnext_tiny.fb_in22k_ft_in1k", "revision": "bc48a87f119bae1b06418f5340bfa97ef75d4609",
                 "file": "model.safetensors", "sha256": "77b619e187de71bce58721689da0c009e84cc20677293d7d43105307e34d868a"},
}
KAGGLE = {"fer": "deadskull7/fer2013", "celeba": "jessicali9530/celeba-dataset"}
ZENODO = {"ravdess": "1188976", "grid": "3625687"}

FER_ROWS = 35_887
FER_EMOTIONS = ("neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt")
FER_SPLIT = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
CELEBA_SPLIT = {"0": "train", "1": "val", "2": "test"}  # by person, as published
CELEBA_PER_CELL = {"train": 6000, "val": 500, "test": 500}  # cells: smiling or not, mouth open or not
RAVDESS_ACTORS = {"train": range(1, 13), "val": range(13, 17), "test": range(17, 25)}
RAVDESS_NAME = re.compile(r"^(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)-(\d\d)\.mp4$")
RAVDESS_GROUP = {"01": "neutral", "02": "neutral", "03": "laugh", "04": "other", "05": "other", "06": "startled", "07": "other", "08": "startled"}
GRID_TALKERS = {"train": range(1, 7), "val": range(7, 9), "test": range(9, 13)}
GRID_CLIPS = 40  # per talker
SHARES = {"fer": .45, "celeba": .25, "ravdess": .2, "grid": .1}  # of the training samples
VIDEO = (".mpg", ".mpeg", ".mp4", ".avi", ".mov")
IMAGE = (".jpg", ".jpeg", ".png")


def seeded(*what) -> np.random.Generator:
    """A generator of its own for each picture, the same in every process and notebook."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, what)).encode())])


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---- which pictures, and what they show -------------------------------------------------------------

def ferplus_target(votes: dict[str, int]) -> tuple[list[float], str] | None:
    """(shares of the taggers who saw laugh and startled, group), or None where they did not agree it is a face."""
    known = sum(votes[e] for e in FER_EMOTIONS)
    if known <= votes["unknown"] + votes["nf"]:
        return None
    share = {e: votes[e] / known for e in FER_EMOTIONS}
    y = [round(share["happiness"], 4), round(share["surprise"] + share["fear"], 4)]
    group = "laugh" if y[0] >= .5 else "startled" if y[1] >= .5 else "neutral" if share["neutral"] >= .5 else "other"
    return y, f"fer-{group}"


def read_ferplus(path: Path) -> list[dict[str, int | str]]:
    with open(path, newline="") as f:
        return [{k.strip().lower(): (v if k.strip().lower() in ("usage", "image name") else int(v or 0)) for k, v in row.items()}
                for row in csv.DictReader(f)]


def find_file(folder: Path, name: str) -> Path | None:
    """A file in a folder or up to two folders below (a folder of 200,000 pictures is not listed)."""
    return next((p for pattern in (name, f"*/{name}", f"*/*/{name}") for p in sorted(Path(folder).glob(pattern))), None)


def check_fer(path: Path) -> None:
    """Stop early when the Kaggle copy is not the file the labels belong to."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if [c.strip() for c in reader.fieldnames or []] != ["emotion", "pixels", "Usage"]:
            raise SystemExit(f"{path}: columns {reader.fieldnames}, expected emotion, pixels, Usage")
        rows = sum(1 for _ in reader)
    if rows != FER_ROWS:
        raise SystemExit(f"{path}: {rows} rows, expected {FER_ROWS}")


def read_fer(path: Path, plus: list[dict], limit: int | None = None) -> tuple[list[dict], np.ndarray]:
    """(items, pictures [n, 48, 48]): FER2013's pictures with FER+'s labels (same order)."""
    items, pictures, taken, happy = [], [], Counter(), []
    with open(path, newline="") as f:
        for n, (row, label) in enumerate(zip(csv.DictReader(f), plus, strict=True)):
            usage = row["Usage"]
            if usage != label["usage"]:
                raise SystemExit(f"{path}: row {n} is {usage}, FER+ says {label['usage']}")
            if row["emotion"] == "3":  # FER2013's own label for happy
                happy.append(label["happiness"] >= 5)
            split, target = FER_SPLIT[usage], ferplus_target(label)
            if target is None or (limit and taken[split, target[1]] >= limit):
                continue
            taken[split, target[1]] += 1
            items.append({"key": f"fer/{n:05d}", "src": "fer", "split": split, "kind": "still", "y": target[0], "group": target[1],
                          "train": True, "row": len(pictures)})
            pictures.append(np.array(row["pixels"].split(), np.uint8).reshape(48, 48))
    if sum(happy) < .7 * len(happy):
        raise SystemExit(f"{path}: FER+ calls {sum(happy)} of FER2013's {len(happy)} happy faces happy: not in the same order")
    return items, np.stack(pictures)


def choose_celeba(folder: Path, per_cell: dict[str, int], seed: int = SEED) -> list[dict]:
    """CelebA pictures, the same number per cell (smiling or not, mouth open or not) and split. ``startled`` is
    unknown (None): CelebA does not label it."""
    attrs, partition, sample = (find_file(folder, n) for n in ("list_attr_celeba.csv", "list_eval_partition.csv", "000001.jpg"))
    if not attrs or not partition or not sample:
        raise SystemExit(f"{folder}: no list_attr_celeba.csv, list_eval_partition.csv or pictures in it")
    with open(partition, newline="") as f:
        split_of = {r["image_id"]: CELEBA_SPLIT[r["partition"]] for r in csv.DictReader(f)}
    cells = defaultdict(list)
    with open(attrs, newline="") as f:
        for r in csv.DictReader(f):
            cells[split_of[r["image_id"]], r["Smiling"].strip() == "1", r["Mouth_Slightly_Open"].strip() == "1"].append(r["image_id"])
    rnd, items = random.Random(f"{seed}-celeba"), []
    for (split, smiling, opened), names in sorted(cells.items()):
        names = sorted(names)
        rnd.shuffle(names)
        for name in sorted(names[:per_cell[split]]):
            items.append({"key": f"celeba/{Path(name).stem}", "src": "celeba", "split": split, "kind": "still", "train": True,
                          "y": [float(smiling), None], "path": str(sample.parent / name),
                          "group": "celeba-smile" if smiling else "celeba-open" if opened else "celeba-closed"})
    return items


def check(args) -> dict:
    check_fer(args.fer)
    got = Counter((i["split"], i["group"]) for i in choose_celeba(args.celeba, CELEBA_PER_CELL))
    want = {(s, g): cells * n for s, n in CELEBA_PER_CELL.items() for g, cells in (("celeba-smile", 2), ("celeba-open", 1), ("celeba-closed", 1))}
    if got != want:
        raise SystemExit(f"{args.celeba}: chosen {dict(got)}, expected {want}")
    print(f"FER2013: {FER_ROWS} rows; CelebA: {sum(got.values())} pictures chosen")
    return {f"{s} {g}": n for (s, g), n in sorted(got.items())}


def ravdess_item(name: str) -> dict | None:
    """What a RAVDESS file name says, for a speech clip with sound and picture; None for the others."""
    m = RAVDESS_NAME.match(name)
    if not m or m.group(1) != "01" or m.group(2) != "01":
        return None
    actor, group = int(m.group(7)), RAVDESS_GROUP[m.group(3)]
    split = next(s for s, actors in RAVDESS_ACTORS.items() if actor in actors)
    strong = m.group(4) == "02"
    # A "happy" line said with normal intensity is often not smiled: it is tested, but not trained on.
    return {"key": f"ravdess/{name[:-4]}", "src": "ravdess", "split": split, "kind": "clip", "group": group, "person": f"actor-{actor:02d}",
            "y": [float(group == "laugh"), float(group == "startled")], "strong": strong, "train": strong or group in ("neutral", "other")}


def grid_clips(names: list[str], talker: int, count: int, seed: int = SEED) -> list[list[str]]:
    """``count`` clips of a GRID archive: a clip is a video, or a folder of numbered pictures (25 a second)."""
    files = [n for n in names if not n.startswith("__MACOSX") and not Path(n).name.startswith(".")]
    clips = [[n] for n in sorted(files) if n.lower().endswith(VIDEO)]
    if not clips:
        folders = defaultdict(list)
        for n in files:
            if n.lower().endswith(IMAGE):
                folders[str(Path(n).parent)].append(n)
        number = lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", Path(n).name)]  # noqa: E731
        clips = [sorted(v, key=number) for _, v in sorted(folders.items())]
    random.Random(f"{seed}-grid-{talker}").shuffle(clips)
    return clips[:count]


def frame_times(seconds: float) -> list[float]:
    """When the app would take a frame of a clip: one per FRAME_S, from the middle of the first."""
    return [FRAME_S / 2 + i * FRAME_S for i in range(max(1, int(seconds / FRAME_S)))]


# ---- what the camera would show -------------------------------------------------------------------

def fit(picture: np.ndarray) -> np.ndarray:
    """A picture as the app's frame: its sides extended to 16:9 (never cut), then scaled to 320x180."""
    import cv2

    h, w = picture.shape[:2]
    wide, tall = max(w, math.ceil(h * 16 / 9)), max(h, math.ceil(w * 9 / 16))
    left, top = (wide - w) // 2, (tall - h) // 2
    picture = cv2.copyMakeBorder(picture, top, tall - h - top, left, wide - w - left, cv2.BORDER_REPLICATE)
    return cv2.resize(picture, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def room(colour: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A plain background around ``colour``, with soft uneven light: float32 [180, 320, 3]."""
    import cv2

    coarse = colour[None, None] + rng.normal(0, 18, (5, 9, 3))
    return cv2.resize(np.clip(coarse, 0, 255).astype(np.float32), (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)


def paste(patch: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int]]:
    """``patch`` somewhere in a room (its middle near the frame's when it is larger): the frame, where it starts."""
    frame = room(np.r_[patch[0], patch[-1]].reshape(-1, 3).mean(axis=0), rng)
    h, w = patch.shape[:2]
    y0, x0 = (int(rng.integers(0, free + 1)) if free >= 0 else free // 2 for free in (HEIGHT - h, WIDTH - w))
    ya, xa, yb, xb = max(0, y0), max(0, x0), min(HEIGHT, y0 + h), min(WIDTH, x0 + w)
    frame[ya:yb, xa:xb] = patch[ya - y0:yb - y0, xa - x0:xb - x0]
    return frame, (y0, x0)


def light(frame: np.ndarray, rng: np.random.Generator, dark: bool) -> np.ndarray:
    """The camera's light and noise; ``dark``: a room lit by the screen."""
    gain = rng.uniform(.15, .35) if dark else rng.uniform(.8, 1.15)
    tint = rng.uniform(.8, 1.2, 3) if dark else rng.uniform(.95, 1.05, 3)
    noise = rng.normal(0, rng.uniform(3, 8) if dark else rng.uniform(0, 4), frame.shape)
    return np.clip(frame * gain * tint + noise, 0, 255).astype(np.uint8)


def render(picture: np.ndarray, item: dict, frame: int, condition: str, variant: int = 0) -> tuple[np.ndarray, tuple[float, float, float] | None]:
    """The 320x180 frame (RGB) the server would get, and where the face is (middle x, y and height; None when that
    is not known). ``condition``: one of CONDITIONS for a clip's frame, "random" in training, "still"."""
    import cv2

    rng = seeded(item["key"], frame, condition, variant)
    if item["kind"] == "clip":
        size, dark = CONDITIONS[condition] if condition in CONDITIONS else (math.exp(rng.uniform(math.log(.25), 0)), bool(rng.random() < .4))
        if size < 1:
            picture = cv2.resize(picture, (round(WIDTH * size), round(HEIGHT * size)), interpolation=cv2.INTER_AREA)
        out, _ = paste(picture, rng)
        return light(out, rng, dark), None
    if picture.ndim == 2:
        picture = np.repeat(picture[..., None], 3, axis=2)
    share = .9 if item["src"] == "fer" else .5  # of the picture's height that is face
    height = math.exp(rng.uniform(math.log(16), math.log(90)))
    scale = height / (share * picture.shape[0])
    w, h = max(8, round(picture.shape[1] * scale)), max(8, round(picture.shape[0] * scale))
    patch = cv2.resize(picture, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out, (y0, x0) = paste(patch, rng)
    return light(out, rng, bool(rng.random() < .3)), (x0 + w / 2, y0 + h / 2, height)


def renders(items: list[dict], splits=SPLITS) -> list[dict]:
    """Every frame to make: in training two variants of a frame or FER picture and one of a CelebA picture (and not
    a longer clip's first and last frame: actors start and end neutral); in validation and test a clip's frame in
    every condition and a picture once."""
    out = []
    for i, item in enumerate(items):
        if item["split"] not in splits:
            continue
        frames = range(item.get("frames", 1))
        if item["split"] == "train":
            if item["train"]:
                frames = frames[1:-1] if len(frames) > 3 else frames
                out += [{"item": i, "frame": f, "cond": "random", "variant": v} for f in frames for v in range(1 if item["src"] == "celeba" else 2)]
        else:
            out += [{"item": i, "frame": f, "cond": c, "variant": 0} for f in frames for c in (CONDITIONS if item["kind"] == "clip" else ("still",))]
    return out


# ---- fetching -----------------------------------------------------------------------------------------

def zenodo_files(record: str, tmp: Path) -> dict[str, dict]:
    """File name -> its download link and MD5, as Zenodo lists them."""
    import em11_compare_data as dl

    listing = json.loads(dl.download(f"https://zenodo.org/api/records/{record}", tmp / f"zenodo-{record}.json", max_bytes=10_000_000).read_text())
    return {f["key"]: {"url": f"https://zenodo.org/api/records/{record}/files/{f['key']}/content", "md5": f["checksum"].removeprefix("md5:"),
                       "size": f["size"]} for f in listing["files"]}


def fetch(entry: dict, dest: Path, tries: int = 3) -> Path:
    """A file kept from an earlier run in the same --tmp, or downloaded and checked; a cut download is fetched again."""
    import em11_compare_data as dl

    for _ in range(tries):
        if not dest.exists():
            dl.download(entry["url"], dest, max_bytes=int(entry["size"] * 1.05) + 1000)
        h = hashlib.md5()
        with open(dest, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() == entry["md5"]:
            return dest
        dest.unlink()
    raise RuntimeError(f"{dest.name}: wrong MD5")


def clip_pictures(source: list[Path], rate: float = 25.0) -> list[np.ndarray]:
    """A clip's frames at frame_times, as the app would scale them (BGR): from a video, or from numbered pictures."""
    import cv2

    if len(source) == 1 and source[0].suffix.lower() in VIDEO:
        cap = cv2.VideoCapture(str(source[0]))
        rate = cap.get(cv2.CAP_PROP_FPS) or rate
        kept, last, n = [], None, 0
        while True:
            ok, picture = cap.read()
            if not ok:
                break
            if n == int((FRAME_S / 2 + len(kept) * FRAME_S) * rate):  # the next of frame_times
                kept.append(fit(picture))
            last, n = picture, n + 1
        cap.release()
        if last is None:
            raise RuntimeError("no picture in the video")
        return (kept or [fit(last)])[:len(frame_times(n / rate))]
    chosen = [source[min(len(source) - 1, int(t * rate))] for t in frame_times(len(source) / rate)]
    out = [cv2.imread(str(p)) for p in chosen]
    if any(p is None for p in out):
        raise RuntimeError("unreadable picture")
    return [fit(p) for p in out]


def write_clip(out: Path, item: dict, source: list[Path]) -> dict:
    import cv2

    folder = out / "frames" / item["key"]
    folder.mkdir(parents=True, exist_ok=True)
    pictures = clip_pictures(source)
    for n, picture in enumerate(pictures):
        if not cv2.imwrite(str(folder / f"{n:02d}.png"), picture):
            raise RuntimeError("could not write a frame")
    return item | {"frames": len(pictures)}


def archive_clips(source: str, number: int, zpath: Path, out: Path, tmp: Path, limit: int | None) -> tuple[list[dict], dict]:
    """(items, failed) of one actor's or talker's archive: the frames are written, the archive is not kept."""
    items, failed = [], {}
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if source == "ravdess":
            wanted = [(i, [n]) for n in sorted(names) if (i := ravdess_item(Path(n).name))]
            if limit:  # a few of every group
                per = Counter()
                wanted = [(i, m) for i, m in wanted if i["strong"] or i["group"] == "neutral" if (per.update([i["group"]]) or per[i["group"]] <= limit)]
        else:
            split = next(s for s, t in GRID_TALKERS.items() if number in t)
            wanted = []
            for members in grid_clips(names, number, limit or GRID_CLIPS):
                first = Path(members[0])
                name = first.stem if len(members) == 1 else first.parent.name
                wanted.append(({"key": f"grid/s{number}-{name}", "src": "grid", "split": split, "kind": "clip", "group": "talking",
                                "person": f"talker-{number:02d}", "y": [0.0, 0.0], "train": True}, members))
        for item, members in wanted:
            folder = tmp / f"{source}-{number}"
            try:
                folder.mkdir(parents=True, exist_ok=True)
                paths = []
                for n, member in enumerate(members):  # our own names: nothing from the archive decides a path
                    paths.append(folder / f"{n:04d}{Path(member).suffix.lower()}")
                    paths[-1].write_bytes(z.read(member))
                items.append(write_clip(out, item, paths))
            except Exception as exc:  # noqa: BLE001 - one bad clip is reported, not fatal
                failed[item["key"]] = f"{type(exc).__name__}: {exc}"
            finally:
                for p in folder.glob("*"):
                    p.unlink()
    if not items:
        raise RuntimeError(f"{zpath.name}: no clip in it ({len(names)} files, {len(failed)} failed)")
    return items, failed


def digest(items: list[dict]) -> str:
    """Which pictures with which labels: two runs with the same digest can be compared."""
    text = "\n".join(sorted(f"{i['key']} {i['split']} {i['group']} {i['y']} {i.get('frames', 1)}" for i in items))
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(args) -> dict:
    """Every source on its own: an archive that cannot be fetched is recorded and the others are used. All of FER+
    and CelebA must be there, and at least one actor of each split."""
    import em11_compare_data as dl

    started, out, tmp = time.time(), Path(args.out), Path(args.tmp)
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    plus = tmp / "fer2013new.csv"
    if not plus.exists():
        dl.download(PINS["ferplus"]["url"], plus, max_bytes=10_000_000)
    check_fer(args.fer)
    items, pictures = read_fer(args.fer, read_ferplus(plus), args.limit)
    np.save(out / "fer.npy", pictures)
    items += choose_celeba(args.celeba, {s: args.limit for s in SPLITS} if args.limit else CELEBA_PER_CELL)
    print(f"{len(items)} pictures", flush=True)

    jobs, failed = [], {}
    for source, people in (("ravdess", RAVDESS_ACTORS), ("grid", GRID_TALKERS)):
        listing = zenodo_files(ZENODO[source], tmp)
        for numbers in people.values():
            for n in list(numbers)[:1] if args.limit else numbers:
                name = f"Video_Speech_Actor_{n:02d}.zip" if source == "ravdess" else f"s{n}.zip"
                jobs.append((source, n, name, listing.get(name)))

    def one(job):
        source, n, name, entry = job
        try:
            if entry is None:
                raise RuntimeError("not in the Zenodo record")
            zpath = fetch(entry, tmp / f"{source}-{name}")
            got = archive_clips(source, n, zpath, out, tmp, args.limit)
            if not args.keep_downloads:
                zpath.unlink()
            return got
        except Exception as exc:  # noqa: BLE001 - recorded
            return [], {f"{source}/{name}": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(args.downloads) as pool:
        for (source, n, name, _), (got, bad) in zip(jobs, pool.map(one, jobs)):
            items += got
            failed |= bad
            print(f"{name}: {len(got)} clips, {len(bad)} failed, {time.time() - started:.0f} s", flush=True)
    for split in SPLITS:
        if not any(i["src"] == "ravdess" and i["split"] == split for i in items):
            raise SystemExit(f"no RAVDESS clip for {split}: {failed}")
    counts = Counter((i["split"], i["group"]) for i in items)
    result = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "digest": digest(items), "limit": args.limit, "pins": PINS,
              "zenodo": ZENODO, "ferplus_sha256": sha256_file(plus), "counts": {f"{s} {g}": n for (s, g), n in sorted(counts.items())},
              "failed": failed, "items": items, "seconds": round(time.time() - started)}
    (out / "manifest.json").write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in ("digest", "counts", "failed", "seconds")}))
    return result


# ---- face finders -------------------------------------------------------------------------------------

def crop_matrix(box, right_eye, left_eye, side: int = CROP, margin: float = 1.3) -> np.ndarray:
    """The 2x3 matrix that takes a face's square (its box, a bit larger, turned so that the eyes are level) to a
    crop. Only the eyes turn it: a smile moves the mouth, and that must stay visible."""
    x, y, w, h = (float(v) for v in box)
    angle = math.atan2(float(left_eye[1]) - float(right_eye[1]), float(left_eye[0]) - float(right_eye[0]))
    scale = side / (margin * max(w, h, 1.0))
    c, s = scale * math.cos(angle), scale * math.sin(angle)
    cx, cy = x + w / 2, y + h / 2
    return np.array([[c, s, side / 2 - c * cx - s * cy], [-s, c, side / 2 + s * cx - c * cy]], np.float64)


class YuNet:
    """OpenCV's YuNet on a 320x180 RGB frame: the crops of up to MAX_FACES faces, the surest first."""

    def __init__(self, model):
        import cv2

        self.cv2 = cv2
        self.net = cv2.FaceDetectorYN.create(str(model), "", (WIDTH, HEIGHT), 0.6, 0.3, 50)

    def crop(self, rgb, matrix):
        return self.cv2.warpAffine(rgb, matrix, (CROP, CROP), flags=self.cv2.INTER_LINEAR, borderMode=self.cv2.BORDER_REPLICATE)

    def __call__(self, rgb):
        _, found = self.net.detect(self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR))
        found = [] if found is None else sorted(found, key=lambda f: -f[14])[:MAX_FACES]
        return [self.crop(rgb, crop_matrix(f[:4], f[4:6], f[6:8])) for f in found]


def pose(matrix: np.ndarray) -> list[float]:
    """Yaw, pitch and roll (radians) of a face from MediaPipe's 4x4 matrix."""
    r = np.asarray(matrix, float)[:3, :3]
    r = r / np.maximum(np.linalg.norm(r, axis=0, keepdims=True), 1e-9)
    return [math.atan2(-r[2, 0], math.hypot(r[0, 0], r[1, 0])), math.atan2(r[2, 1], r[2, 2]), math.atan2(r[1, 0], r[0, 0])]


class Landmarker:
    """MediaPipe Face Landmarker as the server runs it: per face its 52 expression scores (by name) and head pose."""

    def __init__(self, model):
        # MediaPipe imports matplotlib, which refuses to load with the backend a notebook sets for its children
        # (module://matplotlib_inline..., not installed here). Nothing is drawn.
        os.environ["MPLBACKEND"] = "Agg"
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp, self.names = mp, None
        self.net = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), num_faces=MAX_FACES, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True))
        atexit.register(self.net.close)  # as the server closes it, before Python takes the worker apart

    def __call__(self, rgb):
        result = self.net.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        out = []
        for shapes, matrix in zip(result.face_blendshapes, result.facial_transformation_matrixes):
            scores = {s.category_name: s.score for s in shapes}
            self.names = [*sorted(scores), "yaw", "pitch", "roll"]
            out.append(np.array([*(scores[n] for n in sorted(scores)), *pose(matrix)], np.float32))
        return out


def today(x: np.ndarray, names: list[str]) -> np.ndarray:
    """What the server reads off MediaPipe's numbers today, [n, 2]: the smile (encore_server/vision.py), and as a
    stand-in for ``startled``, which it does not read, wide eyes, raised brows and an open mouth."""
    col = lambda n: x[:, names.index(n)]  # noqa: E731
    smile = (col("mouthSmileLeft") + col("mouthSmileRight")) / 2
    wide = (col("browInnerUp") + (col("eyeWideLeft") + col("eyeWideRight")) / 2 + col("jawOpen")) / 3
    return np.stack([smile, wide], axis=1).astype(np.float32)


_worker: dict = {}


def _start(data, detector, model):
    import cv2

    cv2.setNumThreads(1)
    manifest = json.loads((Path(data) / "manifest.json").read_text())
    _worker.update(data=Path(data), items=manifest["items"], fer=np.load(Path(data) / "fer.npy", mmap_mode="r"),
                   find=YuNet(model) if detector == "yunet" else Landmarker(model), detector=detector)


def picture_of(item: dict, frame: int, data: Path, fer) -> np.ndarray:
    import cv2

    if item["src"] == "fer":
        return np.asarray(fer[item["row"]])
    path = item.get("path") or data / "frames" / item["key"] / f"{frame:02d}.png"
    picture = cv2.imread(str(path))
    if picture is None:
        raise RuntimeError(f"unreadable: {path}")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def _find(job: dict):
    """(faces, how many were found, names of the numbers) in one rendered frame; -1 found: unreadable. In training
    one face is kept; a crop of a training picture whose face was missed is taken where the face is known to be."""
    item = _worker["items"][job["item"]]
    try:
        picture = picture_of(item, job["frame"], _worker["data"], _worker["fer"])
    except Exception as exc:  # noqa: BLE001 - counted in faces()
        print(f"{item['key']}: {type(exc).__name__}: {exc}", flush=True)
        return [], -1, None
    rgb, where = render(picture, item, job["frame"], job["cond"], job["variant"])
    find = _worker["find"]
    faces = find(rgb)
    found = len(faces)
    if item["split"] == "train":
        faces = faces[:1]
        if not faces and where and _worker["detector"] == "yunet":
            x, y, h = where
            faces = [find.crop(rgb, crop_matrix((x - h / 2, y - h / 2, h, h), (0, 0), (1, 0), margin=1.1))]
    return faces, found, getattr(find, "names", None)


def faces(args) -> dict:
    """Every rendered frame of the splits through a face finder: FACES/index.json (the frames and how many faces
    were found), and per face its frame's number and its crop (crops.npy) or numbers (numbers.npy)."""
    import multiprocessing as mp

    started, out = time.time(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((Path(args.data) / "manifest.json").read_text())
    jobs = renders(manifest["items"], args.splits.split(","))
    most = sum(1 if manifest["items"][j["item"]]["split"] == "train" else MAX_FACES for j in jobs)
    crops = np.lib.format.open_memmap(out / "crops.npy", "w+", np.uint8, (most, CROP, CROP, 3)) if args.detector == "yunet" else None
    of, numbers, names, n = [], [], None, 0
    # not multiprocessing.Pool: it replaces a worker that cannot start or dies, and waits for its results forever
    with ProcessPoolExecutor(args.workers, mp.get_context("spawn"), _start, (str(args.data), args.detector, str(args.model))) as pool:
        for r, (got, found, named) in enumerate(pool.map(_find, jobs, chunksize=32)):
            jobs[r]["found"] = found
            names = names or named
            for face in got:
                if crops is not None:
                    crops[n] = face
                else:
                    numbers.append(face)
                of.append(r)
                n += 1
            if r % 10_000 == 0:
                print(f"{r}/{len(jobs)} frames, {n} faces, {time.time() - started:.0f} s", flush=True)
    unreadable = sum(j["found"] < 0 for j in jobs)
    if not n or unreadable > len(jobs) / 100:
        raise SystemExit(f"{n} faces in {len(jobs)} frames, {unreadable} of them unreadable")
    if crops is None:
        np.save(out / "numbers.npy", np.stack(numbers))
    else:
        crops.flush()
    np.save(out / "of.npy", np.array(of, np.int32))
    found = Counter((manifest["items"][j["item"]]["split"], j["cond"], j["found"] > 0) for j in jobs)
    result = {"detector": args.detector, "model_sha256": sha256_file(args.model), "data_digest": manifest["digest"], "names": names, "faces": n, "unreadable": unreadable,
              "splits": args.splits, "renders": jobs, "seconds": round(time.time() - started),
              "ms_per_frame": round(1000 * (time.time() - started) * args.workers / max(1, len(jobs)), 1),
              "found": {f"{s} {c}": round(found[s, c, True] / (found[s, c, True] + found[s, c, False]), 4) for s, c, _ in sorted(found)}}
    (out / "index.json").write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in ("detector", "faces", "found", "ms_per_frame", "seconds")}))
    return result


def load_faces(folder: Path, manifest: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    """(index, each face's frame number, crops or numbers) of a ``faces`` run on this data."""
    index = json.loads((folder / "index.json").read_text())
    if index["data_digest"] != manifest["digest"]:
        raise SystemExit(f"{folder}: made from other data")
    x = np.load(folder / ("crops.npy" if index["detector"] == "yunet" else "numbers.npy"), mmap_mode="r")[:index["faces"]]
    return index, np.load(folder / "of.npy"), x


class Training:
    """The training faces of a ``faces`` run: which ones, their soft labels [n, 2] and whether each is known."""

    def __init__(self, index: dict, of: np.ndarray, manifest: dict):
        items = manifest["items"]
        item_of = [items[index["renders"][r]["item"]] for r in of]
        self.faces = np.array([i for i, item in enumerate(item_of) if item["split"] == "train"], np.int64)
        y = [item_of[i]["y"] for i in self.faces]
        self.known = np.array([[v is not None for v in row] for row in y], np.float32)
        self.y = np.array([[v or 0.0 for v in row] for row in y], np.float32)
        src = np.array([item_of[i]["src"] for i in self.faces])
        self.by_source = {s: np.where(src == s)[0] for s in SHARES if (src == s).any()}
        if not self.by_source:
            raise SystemExit("no training face")
        share = sum(SHARES[s] for s in self.by_source)
        self.shares = {s: SHARES[s] / share for s in self.by_source}

    def draw(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """``size`` rows, each source its share, in random order."""
        picked = [rng.choice(rows, max(1, round(size * self.shares[s]))) for s, rows in self.by_source.items()]
        return rng.permutation(np.concatenate(picked))

    def positive_weights(self) -> list[float]:
        """Per output: how much more a positive counts, where they are rare among the samples drawn."""
        mean = lambda values: sum(self.shares[s] * float(values[rows].mean()) for s, rows in self.by_source.items())  # noqa: E731
        out = []
        for j in range(len(OUTPUTS)):
            pos = mean(self.y[:, j] * self.known[:, j])
            out.append(float(np.clip(math.sqrt((mean(self.known[:, j]) - pos) / max(pos, 1e-6)), 1, 4)))
        return out

    def counts(self) -> dict:
        return {"faces": len(self.faces), "by_source": {s: len(r) for s, r in self.by_source.items()},
                "positives": {o: int((self.y[:, j] >= .5).sum()) for j, o in enumerate(OUTPUTS)}}


def fetch_model(args) -> dict:
    """A face finder's file or the ConvNeXt weights, checked against the pin."""
    import em11_compare_data as dl

    pin = PINS[args.name]
    url = pin.get("url") or f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{pin['file']}"
    dl.download(url, args.out, max_bytes=200_000_000)
    got = sha256_file(args.out)
    if not got.startswith(pin.get("sha256") or pin["sha256_start"]):
        raise SystemExit(f"{args.name}: sha256 {got}, expected {pin.get('sha256') or pin['sha256_start'] + '...'}")
    print(f"{args.name}: {args.out} sha256 ok")
    return {"sha256": got}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model", help="fetch a pinned model file")
    m.add_argument("name", choices=("yunet", "landmarker", "convnext"))
    m.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("prepare", help="pick the pictures, fetch the videos, write their frames")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tmp", type=Path, required=True)
    p.add_argument("--fer", type=Path, required=True, help="fer2013.csv")
    p.add_argument("--celeba", type=Path, required=True, help="the CelebA folder")
    p.add_argument("--limit", type=int, help="a few pictures and clips per group, one person per split (preflight)")
    p.add_argument("--downloads", type=int, default=4, help="archives at a time")
    p.add_argument("--keep-downloads", action="store_true")
    f = sub.add_parser("faces", help="find the faces in every rendered frame")
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--detector", choices=("yunet", "mediapipe"), required=True)
    f.add_argument("--model", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--splits", default=",".join(SPLITS))
    f.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    c = sub.add_parser("check", help="stop when the Kaggle datasets are not the expected files")
    c.add_argument("--fer", type=Path, required=True)
    c.add_argument("--celeba", type=Path, required=True)
    return ap


COMMANDS = {"model": fetch_model, "prepare": prepare, "faces": faces, "check": check}


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    COMMANDS[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
