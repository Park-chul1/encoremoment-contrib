"""EM-11 AST fine-tuning (server/tools/em11_ast.py) without torch, models or the network: which added clips
train, what a training sound is, and the loss weights. The LoRA training itself runs only on Kaggle, where
notebook 4's preflight trains a little and checks the saved adapters against the model."""
import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import urllib.error
import zipfile
from collections import Counter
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

em11 = tool.em11  # the copy the tool uses: test_em11_eval.py puts another one in sys.modules

GASP = core.REACTIONS.index("gasp")


# ---- windows, training sounds, weights ----------------------------------------------------------

def test_windows_are_the_servers_and_the_last_one_is_padded():
    made = list(core.stream_windows(np.zeros(5 * 16_000, np.int16)))  # what ServerSession scores
    assert {len(w.pcm) // 2 for w in made} == {tool.WINDOW} and tool.WINDOW == ft.WINDOW
    assert {b.start_ms - a.start_ms for a, b in zip(made, made[1:])} == {tool.HOP * 1000 // 16_000}
    x = np.arange(1, 30_001, dtype=np.float32)
    w = tool.windows(x)
    assert w.shape == (3, 15_600) and w[0, 0] == 1 and w[1, 0] == 7_681 and w[2, 0] == 15_361
    assert w[2, 30_000 - 15_360 - 1] == 30_000 and (w[2, 30_000 - 15_360:] == 0).all()  # silence after the end
    assert tool.windows(np.ones(100, np.float32)).shape == (1, 15_600)
    assert tool.windows(np.ones(15_600, np.float32)).shape == (1, 15_600)
    assert tool.windows(np.ones(15_601, np.float32)).shape == (2, 15_600)


def test_a_training_sound_is_a_random_piece_shift_loudness_and_background():
    clip = (np.sin(np.arange(16_000) * .3) * 6_000).astype(np.int16)
    long = np.random.default_rng(1).integers(-5_000, 5_000, 20 * 16_000).astype(np.int16)
    speech = [np.random.default_rng(2).integers(-3_000, 3_000, 40_000).astype(np.int16)]
    korean = [np.random.default_rng(3).integers(-3_000, 3_000, 40_000).astype(np.int16)]
    same = tool.example(clip, np.random.default_rng(5), speech, korean, .5)
    assert np.array_equal(same, tool.example(clip, np.random.default_rng(5), speech, korean, .5))  # the epoch's seed

    lengths, peaks = set(), []
    for i in range(60):
        x = tool.example(clip, np.random.default_rng(i))
        assert x.dtype == np.float32 and 16_000 <= len(x) < 16_000 + tool.HOP
        lengths.add(len(x))
        peaks.append(np.abs(x).max() * 32_768)
    assert len(lengths) > 30  # it starts anywhere on the window grid
    assert min(peaks) > 6_000 * .5 - 10 and max(peaks) < 6_000 * 2 + 10 and max(peaks) / min(peaks) > 2  # -6 to +6 dB
    cut = {len(tool.example(long, np.random.default_rng(i))) for i in range(5)}
    assert cut == {tool.CROP}
    assert np.abs(tool.example(np.full(16_000, 30_000, np.int16), np.random.default_rng(3))).max() <= 1.0

    plain, rng = tool.example(clip, None, speech, korean, 1.0, crop=8_000), None
    assert np.array_equal(plain, clip[:8_000].astype(np.float32) / 32_768) and rng is None  # validation: as it is


def test_backgrounds_are_korean_speech_half_of_the_time_when_there_is_some(monkeypatch):
    used = Counter()

    def mix(clip, background, snr):
        used[(int(background[0]), snr)] += 1
        return clip.astype(np.float32)

    monkeypatch.setattr(ft, "mix", mix)
    clip, ours, korean = np.zeros(1_000, np.int16), [np.full(10, 1, np.int16)], [np.full(10, 2, np.int16)]
    for i in range(400):
        tool.example(clip, np.random.default_rng(i), ours, korean, .5)
    by = Counter()
    for (who, snr), n in used.items():
        by[who] += n
        assert snr in em11.SNRS
    assert 150 < sum(by.values()) < 250 and 60 < by[1] < 140 and 60 < by[2] < 140
    used.clear()
    for i in range(50):
        tool.example(clip, np.random.default_rng(i), [], korean, 1.0)
        tool.example(clip, np.random.default_rng(i), ours, [], 1.0)
    assert {who for who, _ in used} == {1, 2}
    assert tool.example(clip, np.random.default_rng(1), [], [], 1.0) is not None  # nothing to play


def test_loss_weights_count_only_the_clips_that_say_something_about_a_reaction():
    y, mask = np.zeros((100, 6), np.float32), np.ones((100, 6), np.float32)
    y[:4, GASP] = 1
    y[:50, 0] = 1
    w = tool.loss_weights(y, mask)
    assert w[GASP] == pytest.approx(np.sqrt(96 / 4)) and w[0] == 1.0
    assert w[1] == tool.HYPER["pos_weight_max"]  # no positive
    mask[50:90, GASP] = 0  # 40 sighs
    assert tool.loss_weights(y, mask)[GASP] == pytest.approx(np.sqrt(56 / 4))


def test_every_reaction_starts_from_one_of_its_own_audioset_classes():
    assert set(tool.START_CLASS) == set(core.REACTIONS) and tool.START_CLASS["gasp"] == "Gasp"
    assert all(tool.START_CLASS[r] in core.CLASSES[r] for r in core.REACTIONS)


# ---- Freesound ------------------------------------------------------------------------------------

CC0 = "http://creativecommons.org/publicdomain/zero/1.0/"


def sound(i, name="Gasp", user="ann", tags=("gasp", "breath", "female"), licence=CC0, duration=1.0):
    return {"id": i, "name": name, "username": user, "tags": list(tags), "license": licence, "duration": duration,
            "previews": {"preview-hq-mp3": f"https://cdn.example.invalid/{i}.mp3"}, "url": f"https://freesound.example/{i}"}


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"name": "female_gasp-03.wav"}, None),
    ({"name": "Crowd Gasps"}, None),
    ({"licence": "Attribution"}, None),
    ({"licence": "Creative Commons 0"}, None),
    ({"licence": "https://creativecommons.org/licenses/by/4.0/"}, None),
    ({"licence": "https://creativecommons.org/licenses/by-nc/4.0/"}, "licence not free"),
    ({"licence": "Attribution NonCommercial"}, "licence not free"),
    ({"licence": "http://creativecommons.org/licenses/sampling+/1.0/"}, "licence not free"),
    ({"licence": ""}, "licence unknown"),
    ({"name": "Surprised woman"}, "no gasp in the title"),
    ({"name": "Gasping after a run"}, "no gasp in the title"),
    ({"name": "gasp_and_scream"}, "another sound in the title or tags"),
    ({"name": "Zombie gasp"}, "another sound in the title or tags"),
    ({"name": "Heavy breath gasp"}, "another sound in the title or tags"),
    ({"tags": ("gasp", "moan")}, "another sound in the title or tags"),
    ({"duration": .1}, "too short or too long"),
    ({"duration": 12}, "too short or too long"),
    ({"i": 55}, "in FSD50K"),
    ({"user": "Eva"}, "by an FSD50K eval uploader"),
])
def test_freesound_sounds_are_gasps_with_a_free_licence_that_the_eval_set_does_not_know(change, reason):
    assert tool.freesound_reason(sound(**({"i": 1} | change)), {"55"}, {"eva"}) == reason


def test_freesound_choice_is_fixed_caps_each_uploader_and_numbers_dev_uploaders():
    sounds = [sound(i, user="many") for i in range(20)] + [sound(100, user="Bob"), sound(101, name="Cough", user="bob"), sound(3, user="many")]
    kept, dropped = tool.choose_freesound(sounds, {"0"}, set(), {"bob": 7})
    again, _ = tool.choose_freesound(sounds[::-1], {"0"}, set(), {"bob": 7})
    assert [s["id"] for s in kept] == [s["id"] for s in again]
    assert Counter(s["username"] for s in kept) == {"many": tool.FREESOUND_PER_UPLOADER, "Bob": 1}
    assert {s["username"]: s["uploader"] for s in kept} == {"many": None, "Bob": 7}  # names compared without case
    assert dropped == {"more than 8 by one uploader": 11, "in FSD50K": 1, "no gasp in the title": 1}


def test_freesound_search_reads_every_page_and_sends_the_key_only_to_the_api_over_https(monkeypatch):
    monkeypatch.setattr(tool.time, "sleep", lambda s: None)
    asked = []

    def get(url, headers):
        asked.append((url, headers))
        if len(asked) == 2:
            raise urllib.error.HTTPError(url, 429, "too many", {}, None)
        page = {"results": [sound(len(asked))], "next": "http://freesound.org/apiv2/search/?page=2" if len(asked) == 1 else None}
        return json.dumps(page).encode()

    assert len(tool.freesound_search("k", get)) == 2
    assert len(asked) == 3 and asked[1] == asked[2]
    assert all(u.startswith("https://freesound.org/apiv2/search/") and h == {"Authorization": "Token k"} for u, h in asked)
    assert "k" not in {p.partition("=")[2] for p in asked[0][0].split("?")[1].split("&")}

    with pytest.raises(RuntimeError, match="next page"):
        tool.freesound_search("k", lambda u, h: json.dumps({"results": [], "next": "https://elsewhere.invalid/?page=2"}).encode())

    def refused(url, headers):
        raise urllib.error.HTTPError(url, 401, "no", {}, None)

    with pytest.raises(RuntimeError, match="refused the key"):
        tool.freesound_search("k", refused)


# ---- fetching the added clips -----------------------------------------------------------------

def wav_bytes(samples=8_000):
    import wave

    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16_000)
        w.writeframes(np.full(samples, 1_000, "<i2").tobytes())
    return f.getvalue()


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """No network and no ffmpeg: downloads write what ``pages`` says, conversion copies."""
    pages, asked = {}, []

    def download(url, dest, *, retries=5, max_bytes=None, md5=None, sha256=None):
        asked.append(url)
        if url not in pages:
            raise RuntimeError(f"no such page: {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(pages[url])
        return dest

    def to_16k(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)

    monkeypatch.setattr(dl, "download", download)
    monkeypatch.setattr(em11, "to_16k", to_16k)
    monkeypatch.setattr(tool, "fsd_reference", lambda args, tmp: ({"55"}, {"eva"}, {"bob": 7}))
    return pages, asked


def run_added(tmp_path, *more):
    assert tool.main(["added", "--out", str(tmp_path / "added"), "--tmp", str(tmp_path / "tmp"), *more]) == 0
    return json.loads((tmp_path / "added/manifest.json").read_text())


def vocalsound_zip(train=None):
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        for s in range(4):
            for kind in ("cough", "laughter", "sigh", "sneeze", "sniff", "throatclearing"):
                z.writestr(f"audio_16k/f{s:04d}_0_{kind}.wav", wav_bytes())
        if train:
            z.writestr("datafiles/tr.json", json.dumps({"data": [{"wav": f"/x/{n}.wav"} for n in train]}))
    return f.getvalue()


def test_added_records_each_source_and_goes_on_without_the_ones_that_fail(tmp_path, offline, monkeypatch, capsys):
    pages, asked = offline
    pages[tool.VOCALSOUND_URL] = vocalsound_zip()
    pages["https://cdn.example.invalid/1.mp3"] = wav_bytes()
    monkeypatch.setenv("FREESOUND_KEY", "secret-key")
    monkeypatch.setattr(tool, "freesound_search", lambda key, get: [sound(1, user="Bob"), sound(2), sound(55)])  # 2 has no preview
    m = run_added(tmp_path)

    assert set(m["sources"]) == {"freesound", "vocalsound"} and set(m["failed"]) == {"zeroth"}  # no such page (or no pyarrow here)
    assert m["files"]["freesound/1"]["kind"] == "gasp" and m["files"]["freesound/1"]["uploader"] == 7
    assert "freesound/2" not in m["files"] and "freesound/2" in m["sources"]["freesound"]["failed"]
    assert m["credits"] == {"freesound/1": {"name": "Gasp", "author": "Bob", "license": CC0, "url": "https://freesound.example/1"}}
    assert m["sources"]["freesound"]["dropped"] == {"in FSD50K": 1}
    kinds = Counter(v["kind"] for k, v in m["files"].items() if k.startswith("vocalsound/"))
    assert kinds == {"cough": 4, "sigh": 4, "sneeze": 4, "sniff": 4, "throatclearing": 4}  # no laughs
    assert all((tmp_path / "added/16k" / f"{k}.wav").exists() for k in m["files"])
    assert not (tmp_path / "tmp/vocalsound_16k.zip").exists()
    log = capsys.readouterr().out
    assert "zeroth: FAILED" in log and "secret-key" not in log + json.dumps(m)


def test_added_without_a_key_fetches_the_other_sources(tmp_path, offline, monkeypatch):
    pages, _ = offline
    pages[tool.VOCALSOUND_URL] = vocalsound_zip(train=[f"f{s:04d}_0_cough" for s in range(2)])
    monkeypatch.setenv("FREESOUND_KEY", "  ")
    m = run_added(tmp_path, "--sources", "freesound,vocalsound")
    assert "no Freesound key" in m["failed"]["freesound"]
    assert sorted(m["files"]) == ["vocalsound/f0000_0_cough", "vocalsound/f0001_0_cough"]  # the train split only
    assert m["sources"]["vocalsound"]["split"] == "train"


def test_a_preflights_downloads_are_kept_for_the_full_run_and_a_web_page_is_not_a_zip(tmp_path, offline, monkeypatch):
    pages, asked = offline
    pages[tool.VOCALSOUND_URL] = vocalsound_zip()
    first = run_added(tmp_path, "--sources", "vocalsound", "--limit", "2", "--keep-downloads")
    assert Counter(v["kind"] for v in first["files"].values()) == {k: 2 for k in (*tool.VOCALSOUND_OTHER, tool.VOCALSOUND_SIGH)}
    shutil.rmtree(tmp_path / "added")
    assert len(run_added(tmp_path, "--sources", "vocalsound")["files"]) == 20
    assert asked == [tool.VOCALSOUND_URL] and not (tmp_path / "tmp/vocalsound_16k.zip").exists()

    pages[tool.VOCALSOUND_URL] = b"<html>sign in</html>"
    m = run_added(tmp_path, "--sources", "vocalsound", "--keep-downloads")
    assert "not a zip" in m["failed"]["vocalsound"] and not (tmp_path / "tmp/vocalsound_16k.zip").exists()  # asked again next time
    assert asked[1:] == [tool.VOCALSOUND_URL, tool.VOCALSOUND_COPY["url"]]  # the copy was tried (and is no page here)


def test_vocalsound_comes_from_the_pinned_copy_while_dropbox_has_switched_the_link_off(tmp_path, offline, monkeypatch):
    pages, asked = offline
    archive = vocalsound_zip(train=[f"f{s:04d}_0_cough" for s in range(2)])
    pages[tool.VOCALSOUND_URL] = b"<!DOCTYPE html><title>Dropbox - Link Temporarily Disabled</title>"
    pages[tool.VOCALSOUND_COPY["url"]] = archive
    monkeypatch.setitem(tool.VOCALSOUND_COPY, "sha256", hashlib.sha256(archive).hexdigest())
    first = run_added(tmp_path, "--sources", "vocalsound", "--limit", "2", "--keep-downloads")
    assert first["failed"] == {} and "copy of the authors' 44.1 kHz archive" in first["sources"]["vocalsound"]["archive"]
    assert first["sources"]["vocalsound"]["zip_sha256"] == tool.VOCALSOUND_COPY["sha256"]
    assert sorted(first["files"]) == ["vocalsound/f0000_0_cough", "vocalsound/f0001_0_cough"]
    pages[tool.VOCALSOUND_URL] = vocalsound_zip()  # the link is back: the full run still uses the preflight's archive
    shutil.rmtree(tmp_path / "added")
    second = run_added(tmp_path, "--sources", "vocalsound")
    assert second["files"].keys() == first["files"].keys() and asked == [tool.VOCALSOUND_URL, tool.VOCALSOUND_COPY["url"]]
    assert not list((tmp_path / "tmp").glob("*.zip"))


def test_a_changed_copy_of_vocalsound_is_refused(tmp_path, offline):
    pages, _ = offline
    pages[tool.VOCALSOUND_COPY["url"]] = vocalsound_zip()  # not what is pinned, and Dropbox has no page at all
    m = run_added(tmp_path, "--sources", "vocalsound", "--keep-downloads")
    assert "SHA-256" in m["failed"]["vocalsound"] and not list((tmp_path / "tmp").glob("*.zip"))
    assert tool.VOCALSOUND_COPY["url"].count("/resolve/") == 1 and re.search(r"/resolve/[0-9a-f]{40}/", tool.VOCALSOUND_COPY["url"])


def test_vocalsound_names_the_authors_archive_when_it_is_used(tmp_path, offline):
    pages, asked = offline
    pages[tool.VOCALSOUND_URL] = vocalsound_zip()
    m = run_added(tmp_path, "--sources", "vocalsound")
    assert m["sources"]["vocalsound"]["archive"] == "the authors' 16 kHz archive" and asked == [tool.VOCALSOUND_URL]


def test_a_source_that_gives_no_clip_at_all_counts_as_failed(tmp_path, offline):
    pages, _ = offline
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("audio/other-name.wav", wav_bytes())
    pages[tool.VOCALSOUND_URL] = f.getvalue()
    m = run_added(tmp_path, "--sources", "vocalsound")
    assert "no clip could be used" in m["failed"]["vocalsound"] and m["files"] == m["sources"] == {}


def test_korean_speech_comes_from_many_speakers(tmp_path, offline, monkeypatch):
    pages, asked = offline
    for name in tool.ZEROTH_FILES:
        pages[tool.ZEROTH_REPO + name] = b"parquet"
    monkeypatch.setattr(tool, "ZEROTH_PER_SPEAKER", 3)
    monkeypatch.setattr(tool, "ZEROTH_MAX", 14)

    class Batch:
        def __init__(self, rows):
            self.rows = rows

        def to_pylist(self):
            return self.rows

    class File:
        def __init__(self, path):
            self.part = 0 if "test" in Path(path).name else 1

        def iter_batches(self, batch_size, columns):
            for spk in range(4):
                yield Batch([{"id": f"{self.part}{spk}_{n}", "speaker_id": spk + 10 * self.part, "audio": {"bytes": wav_bytes()}} for n in range(5)])

    pq = argparse.Namespace(ParquetFile=File)
    monkeypatch.setitem(sys.modules, "pyarrow", argparse.Namespace(parquet=pq))
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", pq)
    m = run_added(tmp_path, "--sources", "zeroth")
    assert m["sources"]["zeroth"]["used"] == 14 and m["sources"]["zeroth"]["speakers"] == 5
    assert {v["kind"] for v in m["files"].values()} == {"background"} and len(asked) == 2
    assert not list((tmp_path / "tmp").glob("*.parquet"))


def test_vocalsound_takes_as_many_speakers_as_it_can():
    names = [f"f{s:04d}_{n}_cough" for s in range(3) for n in range(4)] + ["f0001_0_laughter", "m0001_0_sigh", "odd name"]
    chosen = tool.choose_vocalsound(names, set(), per_kind=5)
    assert chosen == tool.choose_vocalsound(names[::-1], set(), per_kind=5)
    coughs = [n for n, k in chosen.items() if k == "cough"]
    assert len(coughs) == 5 and sorted(Counter(n.split("_")[0] for n in coughs).values()) == [1, 2, 2]
    assert chosen["m0001_0_sigh"] == "sigh" and not any("laughter" in n for n in chosen)
    assert set(tool.choose_vocalsound(names, {"f0002_1_cough"}, 5)) == {"f0002_1_cough"}


def test_fsd50ks_ids_and_uploaders_come_from_its_own_files(tmp_path, monkeypatch):
    labels = tmp_path / "labels"
    labels.mkdir()
    for part, ids in (("dev", (1, 2)), ("eval", (3,))):
        extra = ",split" if part == "dev" else ""
        (labels / f"{part}.csv").write_text(f"fname,labels,mids{extra}\n" + "".join(f"{i},Speech,/m/x{',train' if extra else ''}\n" for i in ids))
    zpath = tmp_path / "meta.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("m/dev_clips_info_FSD50K.json", json.dumps({"1": {"uploader": "Zoe "}, "2": {"uploader": "Bob"}}))
        z.writestr("m/eval_clips_info_FSD50K.json", json.dumps({"3": {"uploader": "Eva"}}))
    args = argparse.Namespace(labels=labels, zip=zpath)
    with pytest.raises(RuntimeError, match="MD5"):
        tool.fsd_reference(args, tmp_path)
    import hashlib

    monkeypatch.setitem(ft.METADATA, "md5", hashlib.md5(zpath.read_bytes()).hexdigest())
    ids, ev, numbers = tool.fsd_reference(args, tmp_path)
    assert ids == {"1", "2", "3"} and ev == {"eva"} and numbers == {"bob": 0, "zoe": 1}
    monkeypatch.setitem(ft.METADATA, "file", "dev_clips_info_FSD50K.json")
    out = tmp_path / "uploaders.json"
    ft.uploaders(argparse.Namespace(zip=zpath, out=out))
    assert ft.read_uploaders(out) == {"1": numbers["zoe"], "2": numbers["bob"]}  # the same numbers


# ---- what trains ----------------------------------------------------------------------------------

def test_added_clips_hold_out_uploaders_and_leave_sighs_out_of_gasp(tmp_path):
    files = {"freesound/1": {"kind": "gasp", "uploader": 7}, "freesound/2": {"kind": "gasp", "uploader": None},
             "freesound/3": {"kind": "gasp", "uploader": 8}, "vocalsound/a": {"kind": "cough", "uploader": None},
             "vocalsound/b": {"kind": "sigh", "uploader": None}, "zeroth/z": {"kind": "background", "uploader": None}}
    (tmp_path / "manifest.json").write_text(json.dumps({"created": "x", "files": files, "sources": {}, "failed": {}, "credits": {"c": {}}}))
    items, korean, info = tool.added_clips(tmp_path, {7})
    got = {p.relative_to(tmp_path / "16k").with_suffix("").as_posix(): (y.tolist(), mask.tolist()) for p, y, mask in items}
    ones, gasp = [1.0] * 6, [float(i == GASP) for i in range(6)]
    assert got == {"freesound/2": (gasp, ones), "freesound/3": (gasp, ones), "vocalsound/a": ([0.0] * 6, ones),
                   "vocalsound/b": ([0.0] * 6, [1 - v for v in gasp])}
    assert korean == [tmp_path / "16k/zeroth/z.wav"]
    assert (info["left_out"], info["clips"], info["backgrounds"], info["credits"]) == (1, 4, 1, {"c": {}})
    assert tool.added_clips(None, set()) == ([], [], None) and tool.added_clips(tmp_path / "missing", set()) == ([], [], None)


def test_the_fold_must_be_one_of_the_folds(tmp_path):
    with pytest.raises(SystemExit, match="--fold 5"):
        tool.main(["train", "--data", "d", "--weights", "w", "--uploaders", "u", "--fold", "5", "--out", str(tmp_path / "o")])


def test_ast_lora_is_scored_with_its_adapters_and_its_outputs_are_the_reactions(tmp_path, monkeypatch):
    seen = {}

    class Direct:
        kind, direct, labels, meta = "window", True, list(core.REACTIONS), {"model": "m", "adapter_sha256": "s"}

        def __call__(self, batch):
            return np.tile(np.arange(6, dtype=np.float32) / 10, (len(batch), 1))

    def make(*a, **k):
        seen["adapter"] = a[6] if len(a) > 6 else k.get("adapter")
        return Direct()

    from test_em11_compare import make_data

    folder = make_data(tmp_path / "data")
    monkeypatch.setattr(models, "make_scorer", make)
    assert core.main(["score", "--data", str(folder), "--model", "ast-lora", "--adapter", str(tmp_path / "a.safetensors"),
                      "--weights", "w", "--sets", "dev", "--out", str(tmp_path / "b.npz")]) == 0
    table, metas = core.load_bank(tmp_path / "b.npz")
    assert seen["adapter"] == tmp_path / "a.safetensors"
    assert table and all(np.allclose(v, np.arange(6) / 10) for v in table.values())
    assert metas[0]["variant"] == "ast-lora" and metas[0]["scorer"]["adapter_sha256"] == "s"
