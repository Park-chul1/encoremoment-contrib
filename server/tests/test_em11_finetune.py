"""EM-11 fine-tuning (server/tools/em11_finetune.py) without TensorFlow: which clips train and which
score, the training audio, and how the comparison takes fine-tuned scores. Training and the model
itself run only on Kaggle, where notebook 3's preflight checks them against the TF Hub YAMNet."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "server/tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import em11_compare as core  # noqa: E402
import em11_compare_analysis as analysis  # noqa: E402
import em11_compare_models as models  # noqa: E402
import em11_finetune as ft  # noqa: E402

em11 = ft.em11  # the copy the tool uses: test_em11_eval.py puts another one in sys.modules


def selection(groups):
    return {"eval": {"groups": {"laughter": ["1"], "speech": ["2"]}, core.EVERYDAY: ["3"]},
            "dev": {"groups": groups, core.EVERYDAY: []}}


def test_extra_clips_are_every_unused_reaction_clip_and_a_fixed_sample_of_the_rest():
    labels = {str(i): ({"Laughter"} if i % 3 == 0 else {"Speech"}) for i in range(1, 200)}
    labels["1791"] = {"Laughter"}  # EM-26 ran it (em11_eval.SEEN_IDS)
    labels["7"] = {"Applause", "Music"}
    taken = {"3", "6", "8"}
    chosen = ft.extra_selection(labels, taken, negatives=20)

    assert chosen == ft.extra_selection(labels, taken, negatives=20)  # fixed seed
    assert chosen["positives"] == [f for f in sorted(labels, key=int) if f not in taken | {"1791"}
                                   and labels[f] & core.REACTION_LABELS]
    assert "7" in chosen["positives"] and "1791" not in chosen["positives"]
    assert len(chosen["negatives"]) == 20 and not set(chosen["negatives"]) & taken
    assert not any(labels[f] & core.REACTION_LABELS for f in chosen["negatives"])
    assert chosen["negatives"] == sorted(chosen["negatives"], key=int)


def test_the_comparisons_dev_clips_are_never_extra_clips():
    committed = json.loads(core.SELECTION.read_text())
    taken = ft.taken_dev(selection({"laughter": ["999999999"]}))
    assert "999999999" in taken
    assert set(core.selected_ids(committed, "dev")) <= taken


def test_folds_keep_uploaders_together_split_every_group_evenly_and_select_only_their_clips():
    groups = {"laughter": [str(i) for i in range(23)], "gasp": [str(i) for i in range(100, 107)],
              core.EVERYDAY: [str(i) for i in range(200, 212)]}
    sel = selection(groups)
    everyone = {f: i for i, f in enumerate(f for ids in groups.values() for f in ids)}  # each clip its own uploader
    folds = ft.fold_of(sel, everyone, 5)

    assert folds == ft.fold_of(sel, everyone, 5)
    assert set(folds) == {f"dev/{f}" for ids in groups.values() for f in ids}
    for ids in groups.values():
        sizes = np.bincount([folds[f"dev/{f}"] for f in ids], minlength=5)
        assert sizes.max() - sizes.min() <= 1
    # Uploaders with several clips, across groups: all their clips in one fold, the groups still spread.
    uploader = everyone | {str(i): 900 for i in range(4)} | {"100": 900, "200": 901, "201": 901, "101": 901, "4": 902, "5": 902}
    folds = ft.fold_of(sel, uploader, 5)
    for u in (900, 901, 902):
        assert len({folds[f"dev/{f}"] for f in uploader if uploader[f] == u}) == 1
    for ids in groups.values():
        assert np.bincount([folds[f"dev/{f}"] for f in ids], minlength=5).min() >= 1
    assert ft.held_out_uploaders(folds, uploader, folds["dev/0"]) >= {900}
    assert all(900 not in ft.held_out_uploaders(folds, uploader, k) for k in range(5) if k != folds["dev/0"])
    seen = []
    for k in range(5):
        part = ft.fold_selection(sel, folds, k)
        assert part["fold"] == k
        assert not core.selected_ids(part, "eval")
        assert all(folds[f"dev/{f}"] == k for f in core.selected_ids(part, "dev"))
        assert {s.split for s in core.streams(part, core.SETS)} <= {"dev"}
        seen += core.selected_ids(part, "dev")
    assert sorted(seen) == sorted(f for ids in groups.values() for f in ids)


def test_a_tenth_of_each_group_by_other_uploaders_chooses_the_epoch():
    clips = [("a", i) for i in range(100)] + [("b", 1000 + i // 2) for i in range(60)]  # "b": 30 uploaders, 2 clips each
    train, val = ft.split_training(clips, 10)
    assert (train, val) == ft.split_training(clips, 10)
    assert sorted(train + val) == list(range(len(clips)))
    assert {s: sum(clips[i][0] == s for i in val) for s in "ab"} == {"a": 10, "b": 6}
    assert not {clips[i][1] for i in train} & {clips[i][1] for i in val}


def test_a_fold_model_trains_on_no_clip_by_its_folds_uploaders_and_the_final_model_on_all(tmp_path):
    sel = {"dev": {"groups": {"laughter": ["1", "2"], "speech": ["3", "4"]}}}
    labels = {"dev/1": ["Laughter"], "dev/2": ["Laughter"], "dev/3": ["Speech"], "dev/4": ["Speech"]}
    manifest = {"created": "c", "labels": labels}
    uploader = {"1": 0, "2": 1, "3": 1, "4": 2, "10": 1, "11": 3, "12": 0}
    (tmp_path / "manifest.json").write_text(json.dumps({
        "created": "x", "data_created": "c", "positives": {}, "labels": {"dev/10": ["Laughter"], "dev/11": ["Dog"], "dev/12": ["Dog"]},
        "files": {"dev/10": {}, "dev/11": {}, "dev/12": {}}}))
    assigned = {"dev/1": 0, "dev/2": 1, "dev/3": 1, "dev/4": 0}

    keys, strata, ys, roots, info = ft.training_clips(sel, manifest, assigned, uploader, 1, Path("data"), tmp_path)
    assert keys == ["dev/1", "dev/4", "dev/11", "dev/12"]  # dev/10 is by uploader 1, who has clips in fold 1
    assert strata == ["laughter", "speech", "extra-", "extra-"] and roots == [Path("data")] * 2 + [tmp_path] * 2
    assert info["clips"] == 2 and info["same_uploader_left_out"] == 1
    assert [y.any() for y in ys] == [True, False, False, False]

    keys, *_, info = ft.training_clips(sel, manifest, assigned, uploader, None, Path("data"), tmp_path)
    assert keys == ["dev/1", "dev/2", "dev/3", "dev/4", "dev/10", "dev/11", "dev/12"] and info["same_uploader_left_out"] == 0
    manifest["created"] = "other"
    with pytest.raises(SystemExit, match="other prepared data"):
        ft.training_clips(sel, manifest, assigned, uploader, None, Path("data"), tmp_path)


def test_the_final_model_trains_for_the_median_of_the_fold_models_best_epochs(tmp_path):
    assert ft.final_epochs([{"best_epoch": e} for e in (12, 7, 7, 11, 6)]) == 7
    assert ft.final_epochs([{"best_epoch": e} for e in (0, 1)]) == 1  # a half rounds up
    files = []
    for k, e in enumerate((3, 9, 5)):
        files.append(tmp_path / f"head-{k}.json")
        files[-1].write_text(json.dumps({"best_epoch": e, "weights_sha256": f"s{k}", "history": []}))
    epochs, of = ft.epoch_plan("head", None, ",".join(map(str, files)))
    assert epochs == 5 and of["head-1"] == {"best_epoch": 9, "weights_sha256": "s1"}
    assert ft.epoch_plan("head", 1, ",".join(map(str, files))) == (1, of)  # the preflight
    assert ft.epoch_plan("full", None, None) == (ft.HYPER["epochs"]["full"], {})
    assert ft.epoch_plan("full", 4, None) == (4, {})


def test_uploaders_come_from_fsd50ks_metadata_without_their_names(tmp_path, monkeypatch, capsys):
    info = {"7": {"title": "t", "uploader": "someone"}, "3": {"uploader": "another"}, "12": {"uploader": "someone"},
            "5": {"title": "none"}, "9": {"uploader": " "}}
    z = tmp_path / "FSD50K.metadata.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("FSD50K.metadata/eval_clips_info_FSD50K.json", "{}")
        f.writestr("FSD50K.metadata/dev_clips_info_FSD50K.json", json.dumps(info))
        f.writestr("__MACOSX/FSD50K.metadata/dev_clips_info_FSD50K.json", "junk")
    out = tmp_path / "uploaders.json"
    with pytest.raises(SystemExit, match="md5"):
        ft.main(["uploaders", "--out", str(out), "--zip", str(z)])
    monkeypatch.setitem(ft.METADATA, "md5", hashlib.md5(z.read_bytes()).hexdigest())
    assert ft.main(["uploaders", "--out", str(out), "--zip", str(z)]) == 0
    who = ft.read_uploaders(out)
    assert who["7"] == who["12"] != who["3"]
    assert len(set(who.values())) == 4  # another, someone, and the two clips without a name, each on its own
    assert "someone" not in out.read_text() and "another" not in out.read_text()
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["without"] == 2


def test_folds_stage_writes_the_selections_and_a_digest_the_models_carry(tmp_path):
    groups = {"laughter": ["1", "2", "3", "4"], "speech": ["5", "6"]}
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text(json.dumps({"created": "c", "limit": None, "selection": selection(groups)}))
    up = tmp_path / "uploaders.json"
    up.write_text(json.dumps({"uploader": {"1": 0, "2": 0, "3": 1, "4": 2, "5": 1, "6": 3}}))
    out = tmp_path / "folds"
    assert ft.main(["folds", "--data", str(data), "--out", str(out), "--folds", "2", "--uploaders", str(up)]) == 0
    assigned = json.loads((out / "folds.json").read_text())
    assert assigned["dev/1"] == assigned["dev/2"] and assigned["dev/3"] == assigned["dev/5"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["sha256"] == hashlib.sha256((out / "folds.json").read_bytes()).hexdigest()
    assert (out / "folds.json").read_text() == ft.folds_text(assigned)
    assert summary["groups"]["laughter"] == [sum(assigned[f"dev/{f}"] == k for f in groups["laughter"]) for k in (0, 1)]
    assert sorted(p.name for p in out.iterdir()) == ["fold-0.json", "fold-1.json", "folds.json", "summary.json"]


def test_targets_follow_the_comparisons_reaction_labels():
    assert ft.target({"Cheering", "Applause", "Crowd"}).tolist() == [r in ("cheering", "applause") for r in core.REACTIONS]
    assert not ft.target({"Speech"}).any()


@pytest.mark.parametrize("extra, patches", [(-1, 0), (0, 1), (7679, 1), (7680, 2), (5 * 7680, 6)])
def test_patch_count_matches_yamnets_framing(extra, patches):
    # 0.96 s patches every 0.48 s of 10 ms frames from 25 ms windows: 15,600 samples make one patch
    assert ft.patch_count(ft.WINDOW + extra) == patches


def test_mixing_puts_the_background_at_the_evals_level():
    rng = np.random.default_rng(0)
    clip = (rng.normal(size=16_000) * 3000).astype(np.int16)
    back = (rng.normal(size=4_000) * 300).astype(np.int16)
    for snr in em11.SNRS:
        out = ft.mix(clip, back, snr)
        added = out - clip
        assert len(out) == len(clip)
        assert em11.active_rms(added) == pytest.approx(em11.active_rms(clip) / 10 ** (snr / 20), rel=0.02)
    loud = ft.mix(np.full(16_000, 30_000, np.int16), np.full(100, 30_000, np.int16), 0)
    assert np.abs(loud).max() <= 32_000


def test_batches_crop_pad_and_count_patches():
    rng = np.random.default_rng(1)
    long = (rng.normal(size=12 * em11.RATE) * 1000).astype(np.int16)
    short = np.full(5_000, 100, np.int16)
    waves, counts = ft.batch([long, short], rng, crop=ft.CROP)
    assert waves.shape == (2, ft.CROP) and waves.dtype == np.float32
    assert counts.tolist() == [ft.patch_count(ft.CROP), 1]
    assert np.abs(waves).max() <= 1 and not waves[1, ft.WINDOW:].any()

    fixed, _ = ft.batch([long], None, crop=ft.CROP)  # validation: always the start
    assert np.array_equal(fixed[0], long[:ft.CROP] / 32768)
    mixed, _ = ft.batch([short] * 8, np.random.default_rng(2), backgrounds=[long], mix_p=1.0)
    assert not np.array_equal(mixed[0, :len(short)], short / 32768)


def test_validation_map_skips_reactions_without_a_positive():
    y = np.zeros((4, 6), np.float32)
    y[0, 0] = 1
    s = np.zeros((4, 6), np.float32)
    s[:, 0] = [0.9, 0.1, 0.2, 0.3]
    score, aps = ft.mean_ap(y, s)
    assert score == 1.0 and aps["laughter"] == 1.0 and aps["scream"] is None


def test_yamnets_keras_code_is_checked_against_the_pinned_digests(tmp_path):
    for name in ft.CODE["sha256"]:
        (tmp_path / name).write_text("not the pinned file\n")
    with pytest.raises(SystemExit, match="sha256"):
        ft.Code(tmp_path)


def test_command_line(monkeypatch):
    def train(*more):
        return ["train", "--data", "d", "--code", "c", "--uploaders", "u.json", "--out", "m.h5", *more]

    with pytest.raises(SystemExit, match="--fold 5"):
        ft.main(train("--variant", "head", "--fold", "5"))
    with pytest.raises(SystemExit):
        ft.main(train("--variant", "neither", "--fold", "0"))
    with pytest.raises(SystemExit):
        ft.main(train("--variant", "head"))  # neither a fold nor --all
    with pytest.raises(SystemExit):
        ft.main(train("--variant", "head", "--fold", "0", "--all"))
    with pytest.raises(SystemExit, match="nothing is held out"):
        ft.main(train("--variant", "head", "--all"))
    with pytest.raises(SystemExit, match="goes with --all"):
        ft.main(train("--variant", "head", "--fold", "0", "--epochs-from", "a.json"))
    seen = {}
    monkeypatch.setitem(ft.COMMANDS, "check", lambda a: seen.setdefault("check", {"passed": False}))
    monkeypatch.setitem(ft.COMMANDS, "train", lambda a: seen.setdefault("train", a))
    assert ft.main(["check", "--data", "d", "--code", "c", "--out", "x.json"]) == 1  # a failed check fails
    assert ft.main(train("--variant", "full", "--fold", "4")) == 0
    a = seen["train"]
    assert (a.folds, a.device, a.val_every, a.epochs, a.all) == (5, "cuda:0", ft.HYPER["val_every"], None, False)
    monkeypatch.setitem(ft.COMMANDS, "train", lambda a: seen.setdefault("final", a))
    assert ft.main(train("--variant", "full", "--all", "--epochs-from", "full-0.json,full-1.json")) == 0
    assert seen["final"].all and seen["final"].fold is None and seen["final"].epochs_from == "full-0.json,full-1.json"
    monkeypatch.setitem(ft.COMMANDS, "export", lambda a: seen.setdefault("export", {"passed": False}))
    assert ft.main(["export", "--data", "d", "--code", "c", "--weights", "m.h5", "--out", "x", "--report", "x.json"]) == 1


def test_fine_tuned_scores_go_through_the_comparison(monkeypatch):
    got = {}
    monkeypatch.setattr(models, "main", lambda a: got.setdefault("args", a) and 0)
    core.main(["score", "--data", "d", "--model", "yamnet-ft", "--code", "c", "--weights", "a.h5,b.h5",
               "--sets", "dev", "--out", "x.npz", "--device", "cuda:1"])
    assert got["args"].model == "yamnet-ft" and str(got["args"].weights) == "a.h5,b.h5"
    with pytest.raises(SystemExit, match="needs --code"):
        models.make_scorer("yamnet-ft", None, "cpu", "fp32", code=Path("c"))

    banks = analysis._parse_banks(["yamnet=y.npz", "yamnet-head=e0.npz,d0.npz", "yamnet-full=f.npz"])
    assert banks["yamnet-head"] == [Path("e0.npz"), Path("d0.npz")]
    with pytest.raises(SystemExit):
        analysis._parse_banks(["yamnet-mid=x.npz"])
    timing = [{"variant": "yamnet", "device": "cpu", "threads": 2, "precision": "fp32", "median_ms": 12.5},
              {"variant": "yamnet", "device": "cpu", "threads": None, "precision": "fp32", "median_ms": 4.0}]
    latency = analysis.charged_latency(timing)
    assert latency == {"yamnet": 12.5, "yamnet-head": 12.5, "yamnet-full": 12.5}
    assert analysis.charged_latency([]) == {}


def test_extra_fetches_converts_and_asks_again_for_clips_the_mirror_refused(tmp_path, monkeypatch):
    import em11_compare_data as dl

    data, labels = tmp_path / "data", tmp_path / "labels"
    data.mkdir()
    labels.mkdir()
    (data / "manifest.json").write_text(json.dumps({"created": "c", "selection": selection({"laughter": ["1"]})}))
    (labels / "dev.csv").write_text("fname,labels,mids,split\n1,Laughter,/m/x,train\n2,Laughter,/m/x,train\n"
                                    "3,Speech,/m/y,train\n4,Laughter,/m/x,val\n")
    refused = {"4"}

    def fetch_mirror(split, fname, tmp):
        if fname in refused:
            refused.discard(fname)  # refused once, then served
            raise RuntimeError("HTTP Error 429")
        path = tmp / f"{fname}.raw"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"raw")
        return path

    def to_16k(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        with __import__("wave").open(str(dst), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(em11.RATE)
            w.writeframes(np.zeros(100, "<i2").tobytes())

    monkeypatch.setattr(dl, "fetch_mirror", fetch_mirror)
    monkeypatch.setattr(dl, "pcm_sha256", lambda raw: "pcm")
    monkeypatch.setattr(em11, "to_16k", to_16k)
    monkeypatch.setattr(ft, "RETRY_PAUSE", 0)
    monkeypatch.setattr(ft, "taken_dev", lambda sel: {"1"})
    out = tmp_path / "extra"
    assert ft.main(["extra", "--data", str(data), "--out", str(out), "--labels", str(labels), "--negatives", "5"]) == 0

    m = json.loads((out / "manifest.json").read_text())
    assert sorted(m["files"]) == ["dev/2", "dev/3", "dev/4"] and not m["failed"]
    assert m["selection"] == {"positives": ["2", "4"], "negatives": ["3"]}
    assert m["positives"]["laughter"] == 2 and m["data_created"] == "c"
    assert m["labels"]["dev/3"] == ["Speech"]
    assert not list((tmp_path / "em11-extra-tmp").rglob("*.raw"))  # mirror files are not kept
    clips = core.Clips(out, {"labels": m["labels"], "files": m["files"]})
    assert clips.pcm("dev", "2").size == 100
