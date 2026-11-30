"""Downloads that go wrong the way they did on Kaggle, from a real web server on this machine: cut off, damaged,
busy, gone. The last test runs all of notebook 4 with its real tools against such a server; only torch (training
and scoring), git, pip and the GPUs are stand-ins."""
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import types
import wave
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "server/tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import em11_ast as tool  # noqa: E402
import em11_compare as core  # noqa: E402
import em11_compare_data as dl  # noqa: E402
import em11_compare_models as models  # noqa: E402
import em11_finetune as ft  # noqa: E402

RATE = 16_000
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


class Site:
    """A web server. ``pages``: path -> body; ``first``: path -> what its first answers are instead: ("cut", n bytes),
    ("chunked", n bytes), ("body", other bytes) or ("status", code, headers)."""

    def __init__(self):
        self.pages, self.first, self.asked = {}, {}, []
        site = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                path = self.path.split("?")[0]
                site.asked.append(path)
                self.close_connection = True
                odd = site.first[path].pop(0) if site.first.get(path) else None
                if odd is None and path not in site.pages:
                    odd = ("status", 404, {})
                if odd and odd[0] == "status":
                    self.send_response(odd[1])
                    for k, v in odd[2].items():
                        self.send_header(k, v)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = odd[1] if odd and odd[0] == "body" else site.pages[path]
                self.send_response(200)
                if odd and odd[0] == "chunked":
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(f"{len(body):x}\r\n".encode() + body[:odd[1]])
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[:odd[1]] if odd and odd[0] == "cut" else body)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def site(monkeypatch):
    s = Site()
    s.waits = []
    monkeypatch.setattr(dl, "time", types.SimpleNamespace(time=time.time, sleep=s.waits.append))
    monkeypatch.setattr(tool, "time", types.SimpleNamespace(time=time.time, sleep=lambda n: None))
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    yield s
    s.server.shutdown()
    s.server.server_close()


BODY = bytes(range(256)) * 12_000  # 3 MB: more than one read


@pytest.mark.parametrize("odd", [("cut", 313_548), ("cut", 0), ("cut", 2_900_000), ("chunked", 400), ("status", 503, {}), ("status", 429, {})])
def test_a_download_that_is_cut_off_or_refused_for_now_is_tried_again(tmp_path, site, odd):
    site.pages["/a.zip"], site.first["/a.zip"] = BODY, [odd, odd]
    assert dl.download(site.url + "/a.zip", tmp_path / "a.zip").read_bytes() == BODY
    assert site.asked == ["/a.zip"] * 3 and site.waits == ([60, 60] if 429 in odd else list(dl.WAITS[:2])) and [p.name for p in tmp_path.iterdir()] == ["a.zip"]


def test_a_damaged_download_is_tried_again_and_the_server_says_how_long_to_wait(tmp_path, site):
    site.pages["/a"] = BODY
    site.first["/a"] = [("body", b"x" + BODY[1:]), ("body", b"<html>busy</html>"), ("status", 429, {"Retry-After": "77"}), ("status", 503, {"Retry-After": "9999"})]
    digests = {"md5": hashlib.md5(BODY).hexdigest(), "sha256": hashlib.sha256(BODY).hexdigest()}
    assert dl.download(site.url + "/a", tmp_path / "a", **digests).read_bytes() == BODY
    assert site.waits == [dl.WAITS[0], dl.WAITS[1], 77, 120]


def test_a_download_that_never_comes_whole_leaves_no_file_and_says_what_was_wrong(tmp_path, site):
    site.pages["/a"], site.first["/a"] = BODY, [("cut", 1000)] * 9
    with pytest.raises(RuntimeError, match=f"cut off: 1000 of {len(BODY)} bytes"):
        dl.download(site.url + "/a", tmp_path / "a")
    assert len(site.asked) == 5 and not list(tmp_path.iterdir())
    site.first["/a"] = []
    with pytest.raises(RuntimeError, match=f"a: md5 .*, expected 00 \\({len(BODY)} bytes\\)"):
        dl.download(site.url + "/a", tmp_path / "a", md5="00")
    assert len(site.asked) == 10 and not list(tmp_path.iterdir())


def test_a_page_that_is_gone_or_too_large_is_not_asked_again(tmp_path, site):
    with pytest.raises(Exception, match="404"):
        dl.download(site.url + "/gone", tmp_path / "a")
    site.pages["/big"] = BODY
    with pytest.raises(RuntimeError, match="more than 1000 bytes"):
        dl.download(site.url + "/big", tmp_path / "a", max_bytes=1000)
    assert site.asked == ["/gone", "/big"] and not site.waits and not list(tmp_path.iterdir())


def zipped(files):
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        for name, body in files.items():
            z.writestr(name, body)
    return f.getvalue()


def fsd50k_site(site, monkeypatch, dev, ev, who):
    """FSD50K's two Zenodo files on ``site``: dev and eval clips (id -> labels) and who uploaded each."""
    def csv(rows, extra=""):
        return f"fname,labels,mids{',split' if extra else ''}\n" + "".join(f'{f},"{",".join(v)}",/m/x{extra}\n' for f, v in rows.items())

    site.pages["/gt.zip"] = zipped({"FSD50K.ground_truth/dev.csv": csv(dev, ",train"), "FSD50K.ground_truth/eval.csv": csv(ev)})
    site.pages["/meta.zip"] = zipped({f"FSD50K.metadata/{p}_clips_info_FSD50K.json": json.dumps({f: {"uploader": who(f)} for f in rows})
                                      for p, rows in (("dev", dev), ("eval", ev))})
    md5 = lambda path: hashlib.md5(site.pages[path]).hexdigest()  # noqa: E731
    monkeypatch.setitem(core.PINS, "ground_truth", {"url": site.url + "/gt.zip", "md5": md5("/gt.zip")})
    monkeypatch.setattr(ft, "METADATA", {**ft.METADATA, "url": site.url + "/meta.zip", "md5": md5("/meta.zip")})


def test_fsd50ks_files_are_fetched_once_for_every_stage(tmp_path, site, monkeypatch, capsys):
    fsd50k_site(site, monkeypatch, {"1": ["Laughter"], "2": ["Dog"]}, {"3": ["Gasp"]}, lambda f: f"user{f}")
    site.first = {"/gt.zip": [("cut", 100)], "/meta.zip": [("cut", 100)]}  # what stopped notebook 4 on 2026-11-30
    assert ft.main(["fsd50k", "--out", str(tmp_path / "fsd")]) == 0
    assert "cut off: 100 of" in capsys.readouterr().out and len(site.asked) == 4
    labels, meta = tmp_path / "fsd/FSD50K.ground_truth", tmp_path / "fsd/FSD50K.metadata.zip"
    assert (labels / "dev.csv").exists() and (labels / "eval.csv").exists()
    assert ft.main(["uploaders", "--out", str(tmp_path / "who.json"), "--zip", str(meta)]) == 0
    assert ft.read_uploaders(tmp_path / "who.json") == {"1": 0, "2": 1}
    args = tool.parser().parse_args(["added", "--out", "x", "--labels", str(labels), "--zip", str(meta)])
    assert tool.fsd_reference(args, tmp_path / "t") == ({"1", "2", "3"}, {"user3"}, {"user1": 0, "user2": 1})
    assert len(site.asked) == 4  # nothing more from Zenodo


def test_freesounds_pages_are_asked_again_when_the_server_or_the_connection_fails(site, monkeypatch):
    page = json.dumps({"results": [{"id": 1}], "next": None}).encode()
    site.pages["/api/"], site.first["/api/"] = page, [("status", 502, {}), ("cut", 9), ("body", b"<html>"), ("status", 429, {})]
    monkeypatch.setattr(tool, "FREESOUND_API", site.url + "/api/")
    assert tool.freesound_search("k") == [{"id": 1}] and len(site.asked) == 5
    site.first["/api/"] = [("status", 403, {})]
    with pytest.raises(Exception, match="403"):
        tool.freesound_search("k")


# ---- all of notebook 4 ------------------------------------------------------------------------------

def noise(seconds, seed, rate=RATE, level=.2):
    return (np.random.default_rng(seed).uniform(-level, level, int(seconds * rate)) * 32767).astype("<i2")


def wav(pcm, rate=RATE):
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return f.getvalue()


LABEL = {"laughter": "Laughter", "scream": "Screaming", "gasp": "Gasp", "cheering": "Cheering", "applause": "Applause",
         "shout": "Shout", "speech": "Speech", "music": "Music", "breath_cough": "Cough", core.EVERYDAY: "Dog"}


def prepared(folder):
    """A small em11-data: two eval clips and ten dev clips of every group."""
    sel = {s: {"groups": {g: [] for g in core.GROUPS}, core.EVERYDAY: []} for s in ("eval", "dev")}
    sel["dev"]["groups"][core.EVERYDAY] = []
    files, labels, n = {}, {}, 0
    for g, label in LABEL.items():
        for split, count in (("eval", 2), ("dev", 10)):
            for i in range(count):
                n += 1
                f = str(800_000 + n)
                (sel[split][core.EVERYDAY] if split == "eval" and g == core.EVERYDAY else sel[split]["groups"][g]).append(f)
                path = folder / "16k" / split / f"{f}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(wav(noise(11 if n == 3 else .4 if n == 5 else 1.3 + .1 * (n % 5), n, level=.05 + .3 * (g in core.REACTIONS))))
                key = f"{split}/{f}"
                labels[key] = [label]
                files[key] = {"source": "copy", "sha256_16k": core.sha256_file(path), "samples": dl.frames(path)}
    manifest = {"created": "2026-11-27T10:00:00+00:00", "limit": None, "checks": {"copy_used": True}, "sources": {"copy": len(files)},
                "selection": sel, "labels": labels, "files": files}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "verify-report.md").write_text("ok\n")
    (folder / "code.json").write_text(json.dumps({"repo": "https://example.invalid/repo.git", "commit": "c"}))
    return manifest


class LoudnessScorer:
    """Every model: a window's score is its loudness."""
    kind, meta, labels = "window", {"model": "fake", "device": "cuda:0"}, sorted({n for names in core.CLASSES.values() for n in names})
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None))

    def __init__(self, adapter=None, model="fake"):
        self.meta = {**self.meta, "model": model, **({"adapter_sha256": core.sha256_file(adapter)} if adapter else {})}

    def __call__(self, batch):
        return np.stack([np.full(len(self.labels), min(1.0, float(np.abs(np.frombuffer(p, "<i2")).mean()) / 8_000), np.float32) for p in batch])


def fake_train(a):
    """em11_ast.train without torch: its data, every example and window it would make, and the files it writes."""
    manifest = json.loads((a.data / "manifest.json").read_text())
    selection, uploader = core.chosen(manifest, None, a.selection), ft.read_uploaders(a.uploaders)
    assigned = ft.fold_of(selection, uploader, a.folds)
    keys, strata, ys, roots, extra = ft.training_clips(selection, manifest, assigned, uploader, a.fold, a.data, a.extra)
    waves = [tool.em11.read_pcm(r / "16k" / f"{k}.wav") for k, r in zip(keys, roots)]
    train_i, val_i = ft.split_training([(s, uploader[k.split("/")[1]]) for s, k in zip(strata, keys)], a.val_every)
    held = ft.held_out_uploaders(assigned, uploader, a.fold) | {uploader[keys[i].split("/")[1]] for i in val_i}
    items, korean, added = tool.added_clips(a.added, held)
    backgrounds = [waves[i] for i in train_i if strata[i] in ("speech", "music")]
    train = [waves[i] for i in train_i] + [tool.em11.read_pcm(p) for p, _, _ in items]
    korean = [tool.em11.read_pcm(p) for p in korean]
    batch = a.batch or tool.HYPER["batch"]
    assert len(train) >= batch, f"{len(train)} training clips: not one batch of {batch}"
    for epoch in range(1, (a.epochs or tool.HYPER["epochs"]) + 1):
        for i, x in enumerate(train):
            w = tool.windows(tool.example(x, np.random.default_rng([11, epoch, i]), backgrounds, korean, tool.HYPER["mix"]))
            assert w.shape[1] == tool.WINDOW and 1 <= len(w) <= 11 and np.isfinite(w).all()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(f"adapters {a.selection} {a.fold}".encode())
    a.out.with_suffix(".json").write_text(json.dumps({
        "fold": a.fold, "data_created": manifest["created"], "folds_sha256": hashlib.sha256(ft.folds_text(assigned).encode()).hexdigest(),
        "selection": str(a.selection) if a.selection else None, "weights_sha256": core.sha256_file(a.out), "extra": extra, "added": added,
        "history": [{"val_map": .5}] * ((a.epochs or 4) + 1), "best_epoch": 1, "best_val_map": .5, "train_clips": len(train),
        "trainable": 1, "seconds": 1, "train_positives": {"gasp": int(sum(y[core.REACTIONS.index("gasp")] for _, y, _ in items))}}))


def in_process(argv):
    """One tool command as its own process would end: True, or False with the error printed."""
    main = {"em11_compare.py": core.main, "em11_finetune.py": ft.main, "em11_ast.py": tool.main}[Path(argv[0]).name]
    try:
        return main(argv[1:]) == 0
    except (Exception, SystemExit) as e:  # noqa: BLE001
        print(f"{type(e).__name__}: {e}")
        return False


@needs_ffmpeg
def test_notebook_4_with_its_real_tools_and_a_server_that_cuts_every_source_off_once(tmp_path, site, monkeypatch, capsys):
    data = tmp_path / "prepared/em11-data"
    manifest = prepared(data)
    dev = {k.split("/")[1]: v for k, v in manifest["labels"].items() if k.startswith("dev/")}
    ev = {k.split("/")[1]: v for k, v in manifest["labels"].items() if k.startswith("eval/")}
    extra = {str(900_000 + i): ["Laughter" if i % 2 else "Engine"] for i in range(60)}
    who = lambda f: f"user{int(f) % 40}"  # noqa: E731
    fsd50k_site(site, monkeypatch, dev | extra, ev, who)

    for f in extra:
        site.pages[f"/mirror/{f}.wav"] = wav(noise(1.5, int(f), 44_100), 44_100)
    monkeypatch.setattr(dl, "mirror_url", lambda split, fname: f"{site.url}/mirror/{fname}.wav")
    monkeypatch.setattr(ft, "RETRY_PAUSE", 0)
    licence = "http://creativecommons.org/publicdomain/zero/1.0/"
    sounds = [{"id": i, "name": "Female gasp", "tags": ["gasp"], "username": f"friend{i}", "license": licence, "duration": 1.0,
               "url": "https://freesound.example", "previews": {"preview-hq-mp3": f"{site.url}/preview/{i}.mp3"}} for i in range(1, 9)]
    site.pages["/freesound/"] = json.dumps({"results": sounds, "next": None}).encode()
    for s in sounds:
        site.pages[f"/preview/{s['id']}.mp3"] = wav(noise(1, s["id"]))
    monkeypatch.setattr(tool, "FREESOUND_API", site.url + "/freesound/")
    kinds = (*tool.VOCALSOUND_OTHER, tool.VOCALSOUND_SIGH, "laughter")
    archive = zipped({"vs/readme.txt": "x", "__MACOSX/vs/audio_44k/._f0001_0_cough.wav": b"junk",
                      **{f"vs/audio_44k/f{s:04d}_0_{k}.wav": wav(noise(.8, s, 44_100), 44_100) for s in range(1, 7) for k in kinds}})
    site.pages["/vs16.zip"] = b"<!DOCTYPE html><title>Dropbox - Link Temporarily Disabled</title>"
    site.pages["/vs44.zip"] = archive
    monkeypatch.setattr(tool, "VOCALSOUND_URL", site.url + "/vs16.zip")
    monkeypatch.setattr(tool, "VOCALSOUND_COPY", {"url": site.url + "/vs44.zip", "sha256": hashlib.sha256(archive).hexdigest(), "bytes": len(archive)})
    monkeypatch.setattr(tool, "ZEROTH_REPO", site.url + "/zeroth/")
    for name in tool.ZEROTH_FILES:
        site.pages[f"/zeroth/{name}"] = wav(noise(2, 9))

    class File:
        def __init__(self, path):
            self.body = Path(path).read_bytes()
            assert len(self.body) == len(site.pages[f"/zeroth/{Path(path).name}"]), "half a file was read"
            self.name = Path(path).name[:5]

        def iter_batches(self, batch_size, columns):
            yield types.SimpleNamespace(to_pylist=lambda: [{"id": f"{self.name}{i}", "speaker_id": i, "audio": {"bytes": self.body}} for i in range(5)])

    pq = types.SimpleNamespace(ParquetFile=File)
    monkeypatch.setitem(sys.modules, "pyarrow", types.SimpleNamespace(parquet=pq))
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)
    once = ["/gt.zip", "/meta.zip", "/vs44.zip", "/freesound/", *(f"/zeroth/{n}" for n in tool.ZEROTH_FILES), *(f"/mirror/{f}.wav" for f in list(extra)[:40:3]),
            *(f"/preview/{i}.mp3" for i in (2, 5))]
    site.first = {path: [("cut", len(site.pages[path]) * 9 // 10)] for path in once}

    monkeypatch.setattr(models, "make_scorer", lambda variant, weights, device, precision, threads=None, code=None, adapter=None: LoudnessScorer(
        adapter, "yamnet-ft:head-final" if variant == "yamnet-ft" else "fake"))
    monkeypatch.setitem(tool.COMMANDS, "train", fake_train)
    inputs = tmp_path / "input/notebooks/me"
    (inputs / "prepare").mkdir(parents=True)
    with tarfile.open(inputs / "prepare/em11-data.tar", "w") as t:
        t.add(data, "em11-data")

    three = inputs / "final"  # notebook 3's output, scored by the same tools
    with monkeypatch.context() as m:
        m.setattr(dl, "time", types.SimpleNamespace(time=time.time, sleep=lambda n: None))
        assert ft.main(["uploaders", "--out", str(tmp_path / "who.json")]) == 0
    site.first["/meta.zip"] = [("cut", 1000)]
    assert ft.main(["folds", "--data", str(data), "--out", str(tmp_path / "folds3"), "--uploaders", str(tmp_path / "who.json")]) == 0
    shared = ["--data", str(data), "--threads", "1"]
    for name, variant, *more in [("yamnet", "yamnet")] + [(f"head-eval-{i}", "yamnet-ft", "--sets", "curated,mixed,everyday", "--shard", f"{i}/2") for i in (0, 1)] \
            + [(f"head-dev-{k}", "yamnet-ft", "--sets", "dev", "--selection", str(tmp_path / f"folds3/fold-{k}.json")) for k in range(5)]:
        assert core.main(["score", *shared, "--model", variant, "--out", str(three / f"banks/{name}.npz"), *more]) == 0
    (three / "timing").mkdir()
    assert core.main(["timing", "--data", str(data), "--model", "yamnet", "--threads", "2", "--out", str(three / "timing/yamnet-cpu2.json")]) == 0

    places = {"/kaggle/working": "working", "/kaggle/input": "input", "/tmp/em11-data": "em11-data", "/tmp/ast": "ast", "/tmp/em11-extra": "em11-extra",
              "/tmp/em11-added": "em11-added", "/tmp/preflight": "preflight", "/tmp/em11-uploaders.json": "uploaders.json", "/tmp/em11-fsd50k": "em11-fsd50k"}
    flaky = {"clone": 1, "uv==0.9.5": 1, "snapshot_download": 2}  # commands that fail that often before they work

    def sh(*cmd, check=True, cwd=None, tail=None):
        cmd = [str(c) for c in cmd]
        print("$", *cmd)
        ok = True
        if cmd[0] == "tar":
            with tarfile.open(cmd[2]) as t:
                t.extractall(cmd[4], filter="data")
        elif len(cmd) > 1 and cmd[1].endswith(".py"):
            if cmd[2] in ("analyze", "preflight", "folds"):  # as its own process, like on Kaggle
                done = subprocess.run([sys.executable, *cmd[1:]], capture_output=True, text=True, cwd=ROOT)
                print(done.stdout + done.stderr)
                ok = done.returncode == 0
            else:
                ok = in_process(cmd[1:])
        for word, left in flaky.items():
            if left and any(word in c for c in cmd):
                flaky[word], ok = left - 1, False
        if not ok and check:
            raise subprocess.CalledProcessError(1, cmd)
        return 0 if ok else 1

    def out(*cmd, cwd=None):
        text = " ".join(map(str, cmd))
        return ("f" * 40 if "rev-parse" in text else "2" if "device_count" in text else json.dumps(core.PINS) if "PINS" in text
                else core.PINS["ast"]["sha256"] + "  file")

    def popen(cmd, stdout=None, stderr=None, cwd=None):
        code = 0 if in_process([str(c) for c in cmd[1:]]) else 1
        stdout.write("done\n" if not code else "failed\n")
        stdout.flush()
        return types.SimpleNamespace(returncode=code, poll=lambda: code, terminate=lambda: None)

    for var in ("TF_CPP_MIN_LOG_LEVEL", "FREESOUND_KEY"):
        monkeypatch.setenv(var, "")
    secrets = iter([ConnectionError("no answer"), "secret-key"])

    def get_secret(name):
        if isinstance(got := next(secrets), Exception):
            raise got
        return got

    monkeypatch.setitem(sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=lambda: types.SimpleNamespace(get_secret=get_secret)))
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(Markdown=str, display=lambda *a: None))
    ns = {"__name__": "__main__"}
    book = json.loads((ROOT / "server/tools/kaggle/em11-ast-finetune.ipynb").read_text())
    for i, code in enumerate("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"):
        for a, b in {**places, "/tmp/encoremoment": None}.items():
            code = code.replace(f'"{a}', f'"{tmp_path / b if b else tmp_path / "clone"}')
        exec(compile(code, f"cell {i}", "exec"), ns)
        if "def on_gpus" in code:
            ns.update(sh=sh, out=out, venv=lambda name, requirements: "/venv/bin/python", **{n: TOOLS / f for n, f in (
                ("TOOL", "em11_compare.py"), ("FTOOL", "em11_finetune.py"), ("ATOOL", "em11_ast.py"))},
                subprocess=types.SimpleNamespace(Popen=popen, STDOUT=-2, CalledProcessError=subprocess.CalledProcessError),
                time=types.SimpleNamespace(time=time.time, sleep=lambda s: None))

    log = capsys.readouterr().out
    assert "PREFLIGHT PASSED" in log and ns["FAILED"] == {} and "RUN COMPLETE" in log, log[-4000:]
    assert "secret-key" not in log and ns["KEY"]
    assert not any(site.first[p] for p in once), "a source was not asked"  # each was cut off once, and read whole after
    assert site.asked.count("/gt.zip") == 2 and site.asked.count("/vs44.zip") == 2  # once for the whole run
    trained = json.loads((tmp_path / "working/results/training.json").read_text())
    assert trained["extra"]["clips"] + trained["extra"]["same_uploader_left_out"] == 60 and trained["added"]["failed"] == {}
    sources = trained["added"]["sources"]
    assert sources["freesound"]["used"] == 8 and sources["zeroth"]["used"] == 10 and "44.1 kHz" in sources["vocalsound"]["archive"]
    assert sources["vocalsound"]["used"] == {k: 6 for k in kinds[:-1]} and not any(s["failed"] for s in sources.values())
    for f in (tmp_path / "em11-extra/16k/dev").glob("*.wav"):
        assert abs(dl.frames(f) - 1.5 * RATE) < 50, f"{f.name}: half a clip"
    report = json.loads((tmp_path / "working/results/report.json").read_text())
    assert report["data"]["clean_only"] is False and report["server"]["ast-lora@v3budget"]["found_mixed"]["laughter"]
    assert set(report["banks"]) == {"yamnet", "yamnet-head", "ast-cut1s", "ast-lora"}
    text = (tmp_path / "working/results/report.md").read_text()
    assert "| ast-lora | laughter |" in text and "5 models were trained, each without one fold." in text
    assert report["lora_dev"]["models"] == 5 and report["lora_dev"]["clips"] == report["lora_dev"]["of"] > 0  # all dev clips choose the levels
    assert set(json.loads((tmp_path / "working/results/training-folds.json").read_text())) == set("01234")
