"""The face models' tools (server/tools/face_*.py) without OpenCV, MediaPipe, torch or any download.

A small stand-in for OpenCV is enough to run the data stages. ConvNeXt itself runs only on Kaggle (its notebook's
preflight); here its command line and the parts without torch.
"""
import csv
import json
import math
import os
import subprocess
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import face_convnext as fc  # noqa: E402
import face_data as fd  # noqa: E402
import face_eval as fe  # noqa: E402
import face_head as fh  # noqa: E402

NAMES = sorted(["browInnerUp", "eyeWideLeft", "eyeWideRight", "jawOpen", "mouthSmileLeft", "mouthSmileRight"]) + ["yaw", "pitch", "roll"]


# ---- a stand-in for OpenCV ------------------------------------------------------------------------------

class Video:
    """A "video" is a text file: frames per second, frames, value of the first frame (each next one is 1 more)."""

    def __init__(self, path):
        self.rate, self.frames, self.value = (int(v) for v in Path(path).read_text().split())
        self.at = 0

    def get(self, what):
        return self.rate

    def read(self):
        if self.at >= self.frames:
            return False, None
        self.at += 1
        return True, np.full((72, 128, 3), self.value + self.at - 1, np.uint8)

    def release(self):
        pass


@pytest.fixture
def cv2(monkeypatch):
    def resize(a, size, interpolation=None):
        w, h = size
        rows, cols = (np.arange(n) * m // n for n, m in ((h, a.shape[0]), (w, a.shape[1])))
        return a[rows][:, cols]

    def border(a, top, bottom, left, right, kind):
        return np.pad(a, ((top, bottom), (left, right), (0, 0)), mode="edge")

    def imwrite(path, a):
        with open(path, "wb") as f:
            np.save(f, a)
        return True

    def imread(path):
        try:
            return np.load(path)
        except (OSError, ValueError):
            return None

    fake = types.SimpleNamespace(
        resize=resize, copyMakeBorder=border, imwrite=imwrite, imread=imread, VideoCapture=Video, setNumThreads=lambda n: None,
        cvtColor=lambda a, code: a[..., ::-1], warpAffine=lambda a, m, size, flags=None, borderMode=None: resize(a, size), CAP_PROP_FPS=5,
        COLOR_RGB2BGR=0, COLOR_BGR2RGB=1, INTER_AREA=0, INTER_LINEAR=1, INTER_CUBIC=2, BORDER_REPLICATE=3)
    monkeypatch.setitem(sys.modules, "cv2", fake)
    return fake


# ---- what a picture shows -----------------------------------------------------------------------------

def votes(**given):
    return {**{e: 0 for e in (*fd.FER_EMOTIONS, "unknown", "nf")}, **given}


def test_ferplus_labels_are_shares_of_the_taggers_and_unclear_pictures_are_left_out():
    assert fd.ferplus_target(votes(happiness=8, neutral=2)) == ([.8, 0.0], "fer-laugh")
    assert fd.ferplus_target(votes(surprise=4, fear=3, neutral=3)) == ([0.0, .7], "fer-startled")
    assert fd.ferplus_target(votes(neutral=6, happiness=4)) == ([.4, 0.0], "fer-neutral")
    assert fd.ferplus_target(votes(anger=9, happiness=1)) == ([.1, 0.0], "fer-other")
    assert fd.ferplus_target(votes(nf=10)) is None and fd.ferplus_target(votes(happiness=4, unknown=4, nf=2)) is None


def test_ravdess_names_say_what_an_actor_does_and_who_is_held_out():
    happy = fd.ravdess_item("01-01-03-02-01-02-24.mp4")
    assert (happy["split"], happy["group"], happy["y"], happy["strong"], happy["train"]) == ("test", "laugh", [1.0, 0.0], True, True)
    assert fd.ravdess_item("01-01-03-01-01-02-01.mp4")["train"] is False  # a happy line of normal intensity is often not smiled
    assert fd.ravdess_item("01-01-08-02-01-02-13.mp4")["y"] == [0.0, 1.0]
    assert fd.ravdess_item("01-01-01-01-01-02-12.mp4")["split"] == "train" and fd.ravdess_item("01-01-06-02-01-02-16.mp4")["split"] == "val"
    for other in ("02-01-03-02-01-02-24.mp4", "01-02-03-02-01-02-24.mp4", "notes.txt"):  # no sound, sung, not a clip
        assert fd.ravdess_item(other) is None


def test_no_person_is_in_two_splits():
    for people in (fd.RAVDESS_ACTORS, fd.GRID_TALKERS):
        everyone = [n for numbers in people.values() for n in numbers]
        assert len(everyone) == len(set(everyone))
    assert len(list(fd.RAVDESS_ACTORS["test"])) == 8 and sum(len(r) for r in fd.RAVDESS_ACTORS.values()) == 24
    assert len(list(fd.GRID_TALKERS["test"])) == 4


def write_fer(folder, usages=("Training", "PublicTest", "PrivateTest"), each=4, shuffled=False):
    """fer2013.csv and FER+'s csv, alternating happy and neutral faces."""
    rows = [(u, n % 2) for u in usages for n in range(each)]
    with open(folder / "fer2013.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["emotion", "pixels", "Usage"])
        for n, (u, happy) in enumerate(rows):
            w.writerow([3 if happy else 6, " ".join([str(n)] * 48 * 48), u])
    with open(folder / "fer2013new.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Usage", "Image name", *fd.FER_EMOTIONS, "unknown", "NF"])
        for u, happy in rows:
            happy = happy ^ shuffled
            w.writerow([u, "x.png", 0 if happy else 10, 10 if happy else 0, *[0] * 8])
    return folder / "fer2013.csv", folder / "fer2013new.csv"


def test_fer_pictures_get_ferplus_labels_and_another_order_is_refused(tmp_path, monkeypatch):
    fer, plus = write_fer(tmp_path)
    items, pictures = fd.read_fer(fer, fd.read_ferplus(plus))
    assert pictures.shape == (12, 48, 48) and pictures[3, 0, 0] == 3
    assert [(i["split"], i["group"], i["row"]) for i in items[:5]] == [
        ("train", "fer-neutral", 0), ("train", "fer-laugh", 1), ("train", "fer-neutral", 2), ("train", "fer-laugh", 3), ("val", "fer-neutral", 4)]
    assert len(fd.read_fer(fer, fd.read_ferplus(plus), limit=1)[0]) == 6  # one per split and group
    with pytest.raises(SystemExit, match="rows"):
        fd.check_fer(fer)
    monkeypatch.setattr(fd, "FER_ROWS", 12)
    fd.check_fer(fer)
    fer, plus = write_fer(tmp_path, shuffled=True)
    with pytest.raises(SystemExit, match="same order"):
        fd.read_fer(fer, fd.read_ferplus(plus))
    (tmp_path / "other.csv").write_text("a,b\n1,2\n")
    with pytest.raises(SystemExit, match="columns"):
        fd.check_fer(tmp_path / "other.csv")


def write_celeba(folder, each=3):
    pictures = folder / "img_align_celeba/img_align_celeba"
    pictures.mkdir(parents=True)
    attrs, parts, n = [["image_id", "Mouth_Slightly_Open", "Smiling"]], [["image_id", "partition"]], 0
    for part in "012":
        for smiling in ("1", "-1"):
            for opened in ("1", "-1"):
                for _ in range(each):
                    n += 1
                    name = f"{n:06d}.jpg"
                    with open(pictures / name, "wb") as f:
                        np.save(f, np.full((218, 178, 3), 90, np.uint8))
                    attrs.append([name, opened, smiling])
                    parts.append([name, part])
    for name, rows in (("list_attr_celeba.csv", attrs), ("list_eval_partition.csv", parts)):
        with open(folder / name, "w", newline="") as f:
            csv.writer(f).writerows(rows)
    return folder


def test_celeba_is_balanced_over_smile_and_mouth_and_knows_nothing_about_startled(tmp_path, monkeypatch):
    folder = write_celeba(tmp_path / "celeba")
    items = fd.choose_celeba(folder, {"train": 2, "val": 1, "test": 1})
    count = lambda s, g: sum(i["split"] == s and i["group"] == g for i in items)  # noqa: E731
    assert [count("train", g) for g in ("celeba-smile", "celeba-open", "celeba-closed")] == [4, 2, 2]
    assert [count("test", g) for g in ("celeba-smile", "celeba-open", "celeba-closed")] == [2, 1, 1]
    assert all(i["y"][1] is None and Path(i["path"]).exists() for i in items)
    assert items == fd.choose_celeba(folder, {"train": 2, "val": 1, "test": 1})
    with pytest.raises(SystemExit, match="no list_attr_celeba.csv"):
        fd.choose_celeba(tmp_path / "empty", {})
    fer, _ = write_fer(tmp_path)
    monkeypatch.setattr(fd, "FER_ROWS", 12)
    monkeypatch.setattr(fd, "CELEBA_PER_CELL", {"train": 2, "val": 2, "test": 2})
    assert fd.main(["check", "--fer", str(fer), "--celeba", str(folder)]) == 0
    monkeypatch.setattr(fd, "CELEBA_PER_CELL", {"train": 9, "val": 2, "test": 2})
    with pytest.raises(SystemExit, match="expected"):
        fd.main(["check", "--fer", str(fer), "--celeba", str(folder)])


def test_grid_clips_are_videos_or_folders_of_pictures_in_their_order():
    assert len(fd.grid_clips([f"s1/{n}.mpg" for n in "abcde"] + ["__MACOSX/s1/._a.mpg", "s1/.x.mpg"], 1, 3)) == 3
    frames = [f"s1/{clip}/mouth_{n}.jpg" for clip in ("one", "two") for n in (10, 2, 1)]
    clips = fd.grid_clips(frames, 1, 5)
    assert sorted(clips) == [[f"s1/{c}/mouth_{n}.jpg" for n in (1, 2, 10)] for c in ("one", "two")]


# ---- frames ------------------------------------------------------------------------------------------

def test_a_clip_gives_one_frame_per_half_second(cv2, tmp_path):
    assert fd.frame_times(3.4) == [.25, .75, 1.25, 1.75, 2.25, 2.75] and fd.frame_times(.1) == [.25]
    (tmp_path / "a.mp4").write_text("30 100 5")  # 3.33 s
    got = fd.clip_pictures([tmp_path / "a.mp4"])
    assert [p[0, 0, 0] - 5 for p in got] == [int(t * 30) for t in fd.frame_times(100 / 30)]
    assert all(p.shape == (180, 320, 3) for p in got)
    (tmp_path / "short.mp4").write_text("25 3 5")
    assert len(fd.clip_pictures([tmp_path / "short.mp4"])) == 1
    (tmp_path / "none.mp4").write_text("25 0 5")
    with pytest.raises(RuntimeError):
        fd.clip_pictures([tmp_path / "none.mp4"])
    paths = []
    for n in range(75):  # GRID as pictures: 25 a second
        paths.append(tmp_path / f"{n:03d}.jpg")
        cv2.imwrite(str(paths[-1]), np.full((72, 72, 3), n, np.uint8))
    assert [p[0, 0, 0] for p in fd.clip_pictures(paths)] == [int(t * 25) for t in fd.frame_times(3)]


@pytest.mark.parametrize("shape", [(720, 1280), (218, 178), (100, 400), (48, 48)])
def test_a_picture_becomes_the_apps_frame_without_losing_an_edge(cv2, shape):
    assert fd.fit(np.zeros((*shape, 3), np.uint8)).shape == (180, 320, 3)


def test_a_frame_is_the_same_every_time_and_dark_only_in_the_dark(cv2):
    item = {"key": "ravdess/a", "src": "ravdess", "split": "test", "kind": "clip"}
    picture = np.full((180, 320, 3), 200, np.uint8)
    frames = {c: fd.render(picture, item, 0, c)[0] for c in fd.CONDITIONS}
    assert all(f.shape == (180, 320, 3) and f.dtype == np.uint8 for f in frames.values())
    assert frames["dim"].mean() < 90 < 140 < frames["near"].mean()
    assert np.array_equal(frames["far"], fd.render(picture, item, 0, "far")[0])
    assert not np.array_equal(frames["far"], fd.render(picture, item, 1, "far")[0])


@pytest.mark.parametrize("src,shape", [("fer", (48, 48)), ("celeba", (218, 178, 3))])
def test_a_still_face_is_somewhere_in_the_frame_and_its_place_is_known(cv2, src, shape):
    for n in range(20):
        frame, (x, y, h) = fd.render(np.full(shape, 120, np.uint8), {"key": f"{src}/{n}", "src": src, "split": "train", "kind": "still"}, 0, "random")
        assert frame.shape == (180, 320, 3) and 16 <= h <= 90 and 0 <= x <= 320 and 0 <= y <= 180


def test_renders_train_on_the_middle_of_clips_and_test_every_condition():
    items = [{"split": "train", "train": True, "src": "ravdess", "kind": "clip", "frames": 6}, {"split": "train", "train": False, "src": "ravdess", "kind": "clip", "frames": 6},
             {"split": "train", "train": True, "src": "celeba", "kind": "still"}, {"split": "train", "train": True, "src": "fer", "kind": "still"},
             {"split": "test", "train": False, "src": "ravdess", "kind": "clip", "frames": 2}, {"split": "val", "train": True, "src": "fer", "kind": "still"}]
    got = fd.renders(items)
    of = lambda n: [(r["frame"], r["cond"], r["variant"]) for r in got if r["item"] == n]  # noqa: E731
    assert of(0) == [(f, "random", v) for f in (1, 2, 3, 4) for v in (0, 1)] and of(1) == []
    assert of(2) == [(0, "random", 0)] and of(3) == [(0, "random", 0), (0, "random", 1)]
    assert of(4) == [(f, c, 0) for f in (0, 1) for c in fd.CONDITIONS] and of(5) == [(0, "still", 0)]
    assert {items[r["item"]]["split"] for r in fd.renders(items, ("val", "test"))} == {"val", "test"}


def test_a_crop_holds_the_face_upright_and_never_turns_with_the_mouth():
    m = fd.crop_matrix((100, 50, 40, 40), (110, 65), (130, 65))
    assert np.allclose(m @ [120, 70, 1], [56, 56])  # the middle of the face
    assert np.allclose(m @ [100, 70, 1], [56 - 56 / 1.3, 56])  # its edge, with the margin
    turned = fd.crop_matrix((100, 50, 40, 40), (112, 62), (126, 76))  # the head leans by 45 degrees
    eyes = [turned @ [*p, 1] for p in ((112, 62), (126, 76))]
    assert math.isclose(eyes[0][1], eyes[1][1]) and eyes[0][0] < eyes[1][0]


def test_head_pose_reads_yaw_pitch_and_roll():
    def turn(axis, a):
        c, s = math.cos(a), math.sin(a)
        return np.array({"y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "x": [[1, 0, 0], [0, c, -s], [0, s, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])
    for n, axis in enumerate("yxz"):
        m = np.eye(4)
        m[:3, :3] = turn(axis, .3) * 2.5  # MediaPipe's matrix may hold a scale
        want = [0, 0, 0]
        want[n] = .3
        assert np.allclose(fd.pose(m), want)


def test_todays_smile_is_the_mean_of_both_corners():
    x = np.zeros((2, len(NAMES)), np.float32)
    x[0, NAMES.index("mouthSmileLeft")], x[0, NAMES.index("mouthSmileRight")] = .6, .2
    x[1, NAMES.index("jawOpen")] = .9
    assert np.allclose(fd.today(x, NAMES), [[.4, 0], [0, .3]])


# ---- prepare and faces, whole ----------------------------------------------------------------------------

def archives(monkeypatch, missing=()):
    """Zenodo's records as small archives made here."""
    def listing(record, tmp):
        source = next(s for s, r in fd.ZENODO.items() if r == record)
        people = fd.RAVDESS_ACTORS if source == "ravdess" else fd.GRID_TALKERS
        names = [(f"Video_Speech_Actor_{n:02d}.zip" if source == "ravdess" else f"s{n}.zip", n) for ns in people.values() for n in ns]
        return {name: {"url": source, "md5": "", "size": n} for name, n in names if name not in missing}

    def fetch(entry, dest):
        with zipfile.ZipFile(dest, "w") as z:
            n = entry["size"]
            if entry["url"] == "ravdess":
                for emotion, strength in (("01", 1), ("03", 2), ("03", 1), ("04", 2), ("08", 2)):
                    z.writestr(f"Actor_{n:02d}/01-01-{emotion}-{strength:02d}-01-01-{n:02d}.mp4", "30 90 20")
                z.writestr(f"Actor_{n:02d}/02-01-03-02-01-01-{n:02d}.mp4", "30 90 20")  # the same without sound
                z.writestr(f"Actor_{n:02d}/01-01-05-02-01-01-{n:02d}.mp4", "30 0 20")  # broken
            else:
                for c in range(3):
                    z.writestr(f"s{n}/clip{c}.mpg", "25 75 60")
        return dest

    monkeypatch.setattr(fd, "zenodo_files", listing)
    monkeypatch.setattr(fd, "fetch", fetch)
    import em11_compare_data as dl
    monkeypatch.setattr(dl, "download", lambda url, dest, **kw: pytest.fail(f"download of {url}"))


def test_a_cut_download_is_fetched_again_and_a_wrong_file_is_refused(tmp_path, monkeypatch):
    import hashlib

    import em11_compare_data as dl
    sent = []

    def download(url, dest, max_bytes=None):
        sent.append(url)
        dest.write_bytes(b"who" if len(sent) == 1 else b"whole")

    monkeypatch.setattr(dl, "download", download)
    entry = {"url": "u", "md5": hashlib.md5(b"whole").hexdigest(), "size": 5}
    assert fd.fetch(entry, tmp_path / "a.zip").read_bytes() == b"whole" and len(sent) == 2
    assert fd.fetch(entry, tmp_path / "a.zip") and len(sent) == 2  # kept
    with pytest.raises(RuntimeError, match="wrong MD5"):
        fd.fetch({**entry, "md5": "x"}, tmp_path / "b.zip")
    assert len(sent) == 5 and not (tmp_path / "b.zip").exists()


def prepared(tmp_path, monkeypatch, *more, missing=()):
    archives(monkeypatch, missing)
    fer, plus = write_fer(tmp_path, each=8)
    celeba = write_celeba(tmp_path / "celeba")
    tmp, out = tmp_path / "tmp", tmp_path / "data"
    tmp.mkdir(exist_ok=True)
    (tmp / "fer2013new.csv").write_bytes(plus.read_bytes())
    monkeypatch.setattr(fd, "FER_ROWS", 24)
    monkeypatch.setattr(fd, "CELEBA_PER_CELL", {"train": 2, "val": 1, "test": 1})
    assert fd.main(["prepare", "--out", str(out), "--tmp", str(tmp), "--fer", str(fer), "--celeba", str(celeba), *more]) == 0
    return out, tmp, json.loads((out / "manifest.json").read_text())


def test_prepare_writes_the_frames_of_every_person_and_keeps_no_archive(cv2, tmp_path, monkeypatch):
    out, tmp, manifest = prepared(tmp_path, monkeypatch, missing=("s3.zip",))
    assert manifest["counts"]["test laugh"] == 16 and manifest["counts"]["test talking"] == 12
    assert len([k for k in manifest["failed"] if k.startswith("ravdess/01-01-05")]) == 24  # each broken clip is named
    assert manifest["failed"]["grid/s3.zip"].startswith("RuntimeError: not in the Zenodo record")
    for item in manifest["items"]:
        if item["kind"] == "clip":
            assert len(list((out / "frames" / item["key"]).glob("*.png"))) == item["frames"] == 6
    assert not list(tmp.glob("*.zip")) and np.load(out / "fer.npy").shape == (24, 48, 48)
    again = json.loads(json.dumps(manifest["items"]))
    assert fd.digest(again) == manifest["digest"]
    again[0]["y"] = [.5, 0]
    assert fd.digest(again) != manifest["digest"]


def test_prepare_for_the_preflight_takes_one_person_per_split_and_keeps_the_archives(cv2, tmp_path, monkeypatch):
    out, tmp, manifest = prepared(tmp_path, monkeypatch, "--limit", "1", "--keep-downloads")
    assert sorted({i["person"] for i in manifest["items"] if i["src"] == "ravdess"}) == ["actor-01", "actor-13", "actor-17"]
    assert sum(i["src"] == "grid" for i in manifest["items"]) == 3 and len(list(tmp.glob("*.zip"))) == 6


def test_prepare_stops_without_an_actor_to_test_on(cv2, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no RAVDESS clip for test"):
        prepared(tmp_path, monkeypatch, missing=[f"Video_Speech_Actor_{n:02d}.zip" for n in fd.RAVDESS_ACTORS["test"]])


def test_a_path_in_an_archive_decides_no_path_here(cv2, tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("../../evil/clip.mpg", "25 75 60")
        z.writestr("/abs/other.mpg", "25 75 60")
    items, failed = fd.archive_clips("grid", 1, tmp_path / "a.zip", tmp_path / "out", tmp_path / "tmp", None)
    assert sorted(i["key"] for i in items) == ["grid/s1-clip", "grid/s1-other"] and not failed
    written = [p for p in tmp_path.rglob("*") if p.is_file() and p.name != "a.zip"]
    assert written and all((tmp_path / "out") in p.parents for p in written)


class HerePool:
    """The pool of worker processes, in this process."""

    def __init__(self, workers, context, start, args):
        start(*args)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, f, jobs, chunksize=1):
        return map(f, jobs)


@pytest.fixture
def found_faces(cv2, tmp_path, monkeypatch):
    """prepare and both face finders, stood in: a face is found except in every fifth frame; MediaPipe's numbers carry
    the label, so that a network can learn it."""
    monkeypatch.setattr(fd, "ProcessPoolExecutor", HerePool)
    out, _, manifest = prepared(tmp_path, monkeypatch)
    current = {}

    def render(picture, item, frame, cond, variant=0):
        assert picture is not None
        current.update(item=item, rng=fd.seeded(item["key"], frame, cond, variant))
        return None, None if item["kind"] == "clip" else (160, 90, 40)

    class Net:
        names = None

        def __init__(self, model):
            pass

        def crop(self, rgb, matrix):
            return np.full((fd.CROP, fd.CROP, 3), 7, np.uint8)

        def __call__(self, rgb):
            return [] if current["rng"].random() < .2 else [np.full((fd.CROP, fd.CROP, 3), 1, np.uint8)] * 2

    class Marks(Net):
        def __call__(self, rgb):
            self.names = NAMES
            rng, y = current["rng"], current["item"]["y"]
            if rng.random() < .2:
                return []
            x = rng.normal(0, .3, len(NAMES))
            x[NAMES.index("mouthSmileLeft")] += y[0] * 2
            x[NAMES.index("jawOpen")] += (y[1] or 0) * 2
            return [x.astype(np.float32)]

    monkeypatch.setattr(fd, "render", render)
    monkeypatch.setattr(fd, "YuNet", Net)
    monkeypatch.setattr(fd, "Landmarker", Marks)
    model = tmp_path / "finder.bin"
    model.write_bytes(b"x")
    for detector in ("yunet", "mediapipe"):
        assert fd.main(["faces", "--data", str(out), "--detector", detector, "--model", str(model), "--out", str(tmp_path / detector), "--workers", "1"]) == 0
    return out, tmp_path, manifest


def test_faces_are_kept_with_their_frames_and_a_missed_training_face_is_cropped_anyway(found_faces):
    data, folder, manifest = found_faces
    index, of, crops = fd.load_faces(folder / "yunet", manifest)
    assert crops.shape == (index["faces"], 112, 112, 3) and len(of) == index["faces"] and index["unreadable"] == 0
    renders = index["renders"]
    per = np.bincount(of, minlength=len(renders))
    for r, render in enumerate(renders):
        train = manifest["items"][render["item"]]["split"] == "train"
        if render["found"]:
            assert render["found"] == 2 and per[r] == (1 if train else 2)
        else:
            assert per[r] == (1 if train and manifest["items"][render["item"]]["kind"] == "still" else 0)
    missed = [i for i, r in enumerate(of) if not renders[r]["found"]]
    assert all((crops[i] == 7).all() for i in missed)
    index, of, numbers = fd.load_faces(folder / "mediapipe", manifest)
    assert numbers.shape == (index["faces"], len(NAMES)) and index["names"] == NAMES
    with pytest.raises(SystemExit, match="other data"):
        fd.load_faces(folder / "yunet", {**manifest, "digest": "x"})


def test_an_unreadable_picture_is_counted_and_many_stop_the_run(cv2, tmp_path, monkeypatch):
    item = {"key": "celeba/1", "src": "celeba", "split": "train", "kind": "still", "y": [1.0, None], "train": True, "path": str(tmp_path / "gone.jpg")}
    fd._worker.update(items=[item], data=tmp_path, fer=None, find=None, detector="yunet")
    assert fd._find({"item": 0, "frame": 0, "cond": "random", "variant": 0}) == ([], -1, None)
    monkeypatch.setattr(fd, "ProcessPoolExecutor", HerePool)
    monkeypatch.setattr(fd, "YuNet", lambda model: lambda rgb: [])
    (tmp_path / "manifest.json").write_text(json.dumps({"digest": "d", "items": [item]}))
    np.save(tmp_path / "fer.npy", np.zeros((1, 48, 48), np.uint8))
    with pytest.raises(SystemExit, match="1 of them unreadable"):
        fd.main(["faces", "--data", str(tmp_path), "--detector", "yunet", "--model", str(tmp_path / "manifest.json"), "--out", str(tmp_path / "out")])


# The same command as on Kaggle, in processes of its own, with stand-ins for OpenCV and MediaPipe that can be imported.
IMPORTED = {
    "cv2.py": """
import os
import numpy as np
INTER_AREA, INTER_LINEAR, INTER_CUBIC = range(3)
def setNumThreads(n): pass
def resize(a, size, interpolation=None):
    rows, cols = (np.arange(n) * m // n for n, m in ((size[1], a.shape[0]), (size[0], a.shape[1])))
    return a[rows][:, cols]
def imread(path): os._exit(9)  # as a process without memory ends
""",
    "mediapipe/__init__.py": """
import os
if os.environ.get("MPLBACKEND", "agg").lower() != "agg":  # matplotlib, when it is imported without matplotlib_inline
    raise ValueError(f"Key backend: {os.environ['MPLBACKEND']!r} is not a valid value for backend")
class ImageFormat:
    SRGB = 1
class Image:
    def __init__(self, image_format, data): self.data = data
""",
    "mediapipe/tasks/__init__.py": "",
    "mediapipe/tasks/python/__init__.py": """
class BaseOptions:
    def __init__(self, model_asset_path): self.model = model_asset_path
""",
    "mediapipe/tasks/python/vision.py": f"""
import os
from pathlib import Path
from types import SimpleNamespace as Some
import numpy as np
FaceLandmarkerOptions = Some
class FaceLandmarker:
    @classmethod
    def create_from_options(cls, options):
        self = cls()
        self.model = Path(options.base_options.model)
        if self.model.read_text() == "broken":
            raise RuntimeError("Unable to open the model")
        return self
    def detect(self, image):
        assert image.data.shape == (180, 320, 3)
        return Some(face_blendshapes=[[Some(category_name=n, score=.5) for n in {NAMES[:-3]!r}]],
                    facial_transformation_matrixes=[np.eye(4)])
    def close(self):
        (self.model.parent / f"closed-{{os.getpid()}}").touch()
""",
}


def faces_on_kaggle(folder, model="model", **item):
    """faces with two workers and the environment variable a notebook gives its children: (its process, its output)."""
    for name, text in IMPORTED.items():
        (folder / "lib" / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / "lib" / name).write_text(text)
    item = {"src": "fer", "row": 0, "split": "train", "kind": "still", "y": [1.0, 0.0], "train": True, **item}
    (folder / "manifest.json").write_text(json.dumps({"digest": "d", "items": [{**item, "key": f"x/{i}"} for i in range(100)]}))
    np.save(folder / "fer.npy", np.full((1, 48, 48), 90, np.uint8))
    (folder / "model.task").write_text(model)
    env = {**os.environ, "PYTHONPATH": str(folder / "lib"), "MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    done = subprocess.run([sys.executable, TOOLS / "face_data.py", "faces", "--data", folder, "--detector", "mediapipe", "--model", folder / "model.task",
                           "--out", folder / "out", "--workers", "2"], env=env, capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


def test_mediapipe_starts_with_a_notebooks_matplotlib_setting(tmp_path):
    failed, text = faces_on_kaggle(tmp_path)
    assert not failed, text
    index, of, numbers = fd.load_faces(tmp_path / "out", {"digest": "d"})
    assert index["names"] == NAMES and numbers.shape == (200, len(NAMES)) and index["unreadable"] == 0  # two variants of each
    assert len(list(tmp_path.glob("closed-*"))) == 2  # every worker closed its Landmarker


def test_a_worker_that_cannot_start_ends_the_run_and_says_why(tmp_path):
    failed, text = faces_on_kaggle(tmp_path, model="broken")
    assert failed and "RuntimeError: Unable to open the model" in text
    assert not (tmp_path / "out/index.json").exists()


def test_a_worker_that_dies_ends_the_run(tmp_path):
    failed, text = faces_on_kaggle(tmp_path, src="celeba", path="picture.jpg")
    assert failed and "BrokenProcessPool" in text
    assert not (tmp_path / "out/index.json").exists()


def test_training_draws_each_source_its_share_and_knows_what_is_unknown(found_faces):
    data, folder, manifest = found_faces
    index, of, _ = fd.load_faces(folder / "mediapipe", manifest)
    t = fd.Training(index, of, manifest)
    items = [manifest["items"][index["renders"][of[i]]["item"]] for i in t.faces]
    assert {i["split"] for i in items} == {"train"} and all(i["train"] for i in items)
    assert all((i["src"] == "celeba") == (k[1] == 0) and k[0] == 1 for i, k in zip(items, t.known))
    drawn = t.draw(np.random.default_rng(0), 1000)
    for s, share in fd.SHARES.items():
        assert abs(np.isin(drawn, t.by_source[s]).mean() - share) < .01
    laugh, startled = t.positive_weights()
    assert 1 <= laugh <= startled <= 4


# ---- the network on MediaPipe's numbers --------------------------------------------------------------------

def test_the_networks_gradients_are_right():
    rng = np.random.default_rng(1)
    params = [rng.normal(size=(5, 4)), rng.normal(size=4), rng.normal(size=(4, 2)), rng.normal(size=2)]
    x, y, known, w = rng.normal(size=(7, 5)), rng.random((7, 2)), (rng.random((7, 2)) < .7).astype(float), np.array([1.0, 2.5])
    loss, grads = fh.step(params, x, y, known, w, 0.0)
    for p, g in zip(params, grads):
        for at in np.ndindex(p.shape):
            p[at] += 1e-6
            up = fh.step(params, x, y, known, w, 0.0)[0]
            p[at] -= 2e-6
            down = fh.step(params, x, y, known, w, 0.0)[0]
            p[at] += 1e-6
            assert math.isclose((up - down) / 2e-6, g[at], abs_tol=1e-5)
    assert np.allclose(fh.step(params, x, 1 - y * 0, known * 0, w, 0.0)[1][0], 0)  # nothing known, nothing learnt


def test_the_mirrored_face_swaps_left_and_right():
    x = np.arange(len(NAMES), dtype=float)[None]
    m = fh.mirrored(x, NAMES)
    at = NAMES.index
    assert m[0, at("mouthSmileLeft")] == at("mouthSmileRight") and m[0, at("mouthSmileRight")] == at("mouthSmileLeft")
    assert m[0, at("yaw")] == -at("yaw") and m[0, at("roll")] == -at("roll") and m[0, at("pitch")] == at("pitch") and m[0, at("jawOpen")] == at("jawOpen")
    assert np.array_equal(fh.mirrored(m, NAMES), x)


def test_the_network_learns_is_saved_whole_and_is_compared_with_today(found_faces, capsys):
    data, folder, manifest = found_faces
    of = ["--data", str(data), "--faces", str(folder / "mediapipe")]
    model = folder / "models/head.json"
    assert fh.main(["train", *of, "--out", str(model), "--epochs", "15", "--samples", "2000", "--batch", "64"]) == 0
    spec = json.loads(model.read_text())
    assert spec["parameters"] == len(NAMES) * 32 + 32 + 32 * 2 + 2 and spec["names"] == NAMES and spec["best_val_map"] > .9
    assert spec["limit"] is None and spec["data_digest"] == manifest["digest"] and len(spec["history"]) == 15
    head = fh.load_head(model, NAMES)
    assert head(np.zeros((3, len(NAMES)))).shape == (3, 2)
    with pytest.raises(SystemExit, match="other numbers"):
        fh.load_head(model, NAMES[::-1])
    assert fh.main(["score", *of, "--model", str(model), "--out", str(folder / "items-head.json")]) == 0
    assert fh.main(["today", *of, "--out", str(folder / "items-today.json")]) == 0
    with pytest.raises(SystemExit, match="not MediaPipe"):
        fh.main(["today", "--data", str(data), "--faces", str(folder / "yunet"), "--out", str(folder / "x.json")])
    (folder / "timing.json").write_text('{"cpu_1": {"median_ms": 9}}')
    assert fe.main(["analyze", "--items", str(folder / "items-today.json"), "--items", str(folder / "items-head.json"), "--out", str(folder / "results"),
                    "--timing", str(folder / "timing.json"), "--commit", "abc"]) == 0
    result, text = json.loads((folder / "results/report.json").read_text()), (folder / "results/report.md").read_text()
    assert set(result["models"]) == {"today", "today at 0.20", "mediapipe-head"} and result["models"]["today at 0.20"]["levels"]["laugh"] == .2
    for part in ("mediapipe-head: ", "## `laugh`", "## `startled`", "## Timing: timing", "median_ms", "McNemar"):
        assert part in text
    assert "nan" not in text.lower() and set(result["against_today"]) == {"mediapipe-head"}


def test_the_real_network_has_the_size_the_notebook_says():
    n = 52 + 3
    assert n * fh.HIDDEN + fh.HIDDEN + fh.HIDDEN * 2 + 2 == 1858


# ---- the test --------------------------------------------------------------------------------------------

def row(key, group, y, s, cond="near", split="test", src="ravdess", strong=False, found=1):
    return {"key": key, "cond": cond, "split": split, "src": src, "group": group, "y": y, "strong": strong, "frames": 1, "found": found, "s": s}


def test_a_clip_is_its_strongest_face_and_a_missed_face_is_nothing():
    manifest = {"digest": "d", "items": [{"key": "a", "src": "ravdess", "split": "test", "group": "laugh", "y": [1.0, 0.0], "kind": "clip"},
                                         {"key": "t", "src": "ravdess", "split": "train", "group": "laugh", "y": [1.0, 0.0], "kind": "clip"},
                                         {"key": "f", "src": "fer", "split": "val", "group": "fer-neutral", "y": [.4, .1], "kind": "still"}]}
    renders = [{"item": 1, "frame": 0, "cond": "random", "found": 1}, {"item": 0, "frame": 0, "cond": "near", "found": 2}, {"item": 0, "frame": 1, "cond": "near", "found": 1},
               {"item": 0, "frame": 0, "cond": "far", "found": 0}, {"item": 0, "frame": 1, "cond": "far", "found": -1}, {"item": 2, "frame": 0, "cond": "still", "found": 1}]
    items = fe.Items({"renders": renders}, np.array([0, 1, 1, 2, 5]), manifest)
    got = items.scores(np.array([[1, 1], [.2, .1], [.6, 0], [.3, .4], [.5, .5]]))
    assert [(r["key"], r["cond"], r["frames"], r["found"]) for r in items.rows] == [("a", "near", 2, 2), ("a", "far", 2, 0), ("f", "still", 1, 1)]
    assert got.tolist() == [[.6, .4], [0, 0], [.5, .5]]
    assert items.rows[2]["y"] == [None, 0]  # the taggers disagreed about the smile


def test_the_level_finds_the_most_while_no_group_opens_too_often():
    rows = [row(f"p{n}", "laugh", [1, 0], [.3 + n * .05, 0]) for n in range(10)]
    rows += [row(f"n{n}", "other", [0, 0], [.5 if n == 0 else .42 if n == 1 else .1, 0]) for n in range(10)]
    rows += [row(f"u{n}", "fer-neutral", [None, 0], [.9, 0], src="fer") for n in range(3)]  # unknown: says nothing
    chosen = fe.choose_level(rows, 0)
    assert chosen["level"] == .45 and chosen["val"]["worst_false"] == .1  # .455 would lose the clip at .45
    assert chosen["val"]["found"]["ravdess"] == {"k": 7, "n": 10, "share": .7}
    assert fe.choose_level(rows, 1)["level"] == fe.NEVER  # no positives
    blocked = [row("p", "laugh", [1, 0], [.5, 0]), row("n", "other", [0, 0], [1.0, 0])]
    assert fe.choose_level(blocked, 0)["level"] == fe.NEVER


def test_the_bar_needs_more_clips_found_and_no_more_false_opens():
    a = [row(f"p{n}", "laugh", [1, 0], [.1, 0]) for n in range(12)] + [row("n", "other", [0, 0], [.1, 0])]
    b = [row(f"p{n}", "laugh", [1, 0], [.9, 0]) for n in range(12)] + [row("n", "other", [0, 0], [.1, 0])]
    p = fe.paired(a, b, 0, .5, .5, "near")
    assert (p["found_a"], p["found_b"], p["only_b"], p["false_a"], p["false_b"]) == (0, 12, 12, 0, 0) and fe.verdict(p)
    assert not fe.verdict(fe.paired(b, a, 0, .5, .5, "near"))
    worse = b[:-1] + [row("n", "other", [0, 0], [.9, 0])]
    assert not fe.verdict(fe.paired(a, worse, 0, .5, .5, "near"))
    few = [r for r in b if r["key"] in ("p0", "p1", "n")]
    assert not fe.verdict(fe.paired([r for r in a if r["key"] in ("p0", "p1", "n")], few, 0, .5, .5, "near"))
    with pytest.raises(SystemExit, match="same clips"):
        fe.paired(a, few, 0, .5, .5, "near")


def test_models_of_different_data_are_not_compared():
    files = [{"name": n, "digest": d, "rows": []} for n, d in (("today", "x"), ("convnext", "y"))]
    with pytest.raises(SystemExit, match="different data"):
        fe.compare(files)
    with pytest.raises(SystemExit, match="same name"):
        fe.compare([files[0], files[0]])


# ---- ConvNeXt, the parts without torch -----------------------------------------------------------------------

def test_layers_learn_slower_the_further_they_are_from_the_output():
    names = ["stem.0.weight", "stages.0.blocks.0.conv_dw.weight", "stages.3.blocks.2.mlp.fc1.weight", "head.norm.weight", "head.fc.weight"]
    assert [fc.depth(n) for n in names] == [5, 4, 1, 0, 0]


def test_convnext_waits_no_longer_than_the_server_does():
    from encore_server import session

    assert fc.WAIT_MS == round(1000 * session.FACE_GRACE_S)


def test_the_frame_is_the_servers():
    from encore_server import vision

    assert (fd.WIDTH, fd.HEIGHT) == (vision.WIDTH, vision.HEIGHT)


def test_the_pinned_mediapipe_is_the_servers():
    kaggle = (TOOLS / "kaggle/requirements-face-mediapipe.txt").read_text().splitlines()
    for line in (TOOLS.parents[1] / "deploy/models/requirements-face.txt").read_text().split():
        assert line in kaggle
