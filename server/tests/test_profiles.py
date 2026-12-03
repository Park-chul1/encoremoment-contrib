"""The two versions of the app (encore_server/profiles.py): levels, face rules, model files and start options."""

import hashlib
import inspect
import json
import struct
import tarfile
from pathlib import Path

import pytest

from encore_server import __main__ as command
from encore_server import models, profiles, vision
from encore_server.audio import HOP_MS, WINDOW_MS
from encore_server.contract import SCHEMA, schema_errors
from encore_server.detector import REACTIONS, Frame, ReactionDetector
from encore_server.fusion import TabRules
from encore_server.profiles import DEVICE, PROFILES, SERVER
from encore_server.session import ServerSession

ROOT = Path(__file__).resolve().parents[2]
both = pytest.mark.parametrize("profile", PROFILES.values(), ids=PROFILES)


def run(detector, reaction, sound, faces, n=8):
    """``n`` frames with this score and these faces, then silence; the events' (type, phase)."""
    out = []
    for i in range(n + 12):
        t = 10_000 + i * HOP_MS
        on = i < n
        frame = Frame(t, t + WINDOW_MS, {reaction: sound if on else 0.0}, .5, 1, 1, "off", faces if on else None)
        out += [ev for ev, _ in detector.push(frame)]
    return out


def phases(events):
    return [(e["reaction"]["type"], e["phase"]) for e in events if e["phase"] != "UPDATE"]


@both
def test_every_reaction_of_the_contract_has_levels_and_a_face_rule(profile):
    reaction = SCHEMA["$defs"]["event"]["properties"]["reaction"]["properties"]["type"]["enum"]
    assert tuple(reaction) == REACTIONS == tuple(profile.config.trigger) == tuple(profile.rules())
    for r, rules in profile.rules().items():
        assert rules.strong_audio == profile.config.trigger[r]
        assert 0 < rules.assisted_audio < rules.strong_audio <= 1
        assert rules.face == ("startled" if r in ("scream", "gasp") else "laugh")
        assert rules.face_level == profile.face_levels[rules.face]
    assert profile.config.name == f"{profile.name}-v1" and profile.rules(1234)["gasp"].quiet_ms == 1234


@both
def test_each_reaction_opens_on_its_own_sound_or_on_weaker_sound_with_its_face(profile):
    for reaction, rules in profile.rules().items():
        face = {"laugh": 0.0, "startled": 0.0} | {rules.face: rules.face_level}
        other = {"laugh": 1.0, "startled": 1.0} | {rules.face: 0.0}
        make = lambda: ReactionDetector(profile.config, profile.rules())  # noqa: E731
        whole = [(reaction, "OPEN"), (reaction, "FINAL")]
        assert phases(run(make(), reaction, rules.strong_audio, None)) == whole
        assert phases(run(make(), reaction, rules.assisted_audio, face)) == whole
        assert not run(make(), reaction, rules.assisted_audio, None)
        assert not run(make(), reaction, rules.assisted_audio, other)  # the other face does not count
        assert not run(make(), reaction, rules.assisted_audio * .49, {"laugh": 1.0, "startled": 1.0})  # nor a face alone
        # Without a face model the strong level decides.
        assert phases(run(ReactionDetector(profile.config), reaction, rules.strong_audio, None)) == whole
        assert not run(ReactionDetector(profile.config), reaction, rules.strong_audio - .01, face)


@both
def test_a_short_scream_or_gasp_is_supported_by_one_hop_and_laughter_by_three(profile):
    for reaction, rules in profile.rules().items():
        face = {rules.face: 1.0}
        opened = [bool(run(ReactionDetector(profile.config, profile.rules()), reaction, rules.assisted_audio, face, n=n))
                  for n in (1, 2, 3)]
        assert opened == ([True] * 3 if reaction in ("scream", "gasp") else [False, False, True]), reaction


def test_the_intensity_of_an_event_is_its_own_face_score():
    detector = ReactionDetector(SERVER.config, SERVER.rules())
    frame = Frame(0, WINDOW_MS, {"laughter": 1.0, "gasp": 1.0, "cheering": 1.0}, .1, 1, 1, "off", {"laugh": .9, "startled": .3})
    visual = {ev["reaction"]["type"]: ev["intensity"]["visual"] for ev, _ in detector.push(frame)}
    assert visual == {"laughter": .9, "gasp": .3, "cheering": .9}


def test_without_a_profile_nothing_changes():
    rules = profiles.single()
    assert list(rules) == ["laughter"] and rules["laughter"] == TabRules()
    assert rules["laughter"].name == "fusion-5000ms-3h-a0.25-a0.1-s0.2-q3000"
    assert profiles.single(5000, .3)["laughter"].name.endswith("-s0.3-q5000")
    assert list(ReactionDetector().config.trigger) == ["laughter", "scream", "gasp"]


def session(profile, scores, faces):
    """A session with the camera on, sent one paired packet per 0.5 s; its committed messages."""
    class Sound:
        name = models.tagged("ast-lora" if profile.audio == "ast" else "yamnet-finetuned", "a" * 64)

        def __call__(self, pcm):
            return scores

    class Face:
        name = models.tagged(vision.FaceWorker.NAMES[profile.face], "f" * 64)

        def __call__(self, rgb):
            return faces

    s = ServerSession("demo", Sound(), profile.config, face_model=Face(), rules=profile.rules(99_999))
    for sensor in ("microphone", "camera"):
        s.on_text(json.dumps(dict(schema="encore.v1", session_id="demo", kind="control_update", sensor=sensor, generation=1,
                                  enabled=True, seq=1 if sensor == "microphone" else 2, capture_ms=0,
                                  idempotency_key=f"{sensor}-1")))
    sent = []
    for i in range(12):
        header = json.dumps(dict(schema="encore.v1", session_id="demo", seq=i + 3, kind="audio_chunk", capture_ms=i * 500,
                                 generation=1, chunk=i, samples=8000, encoding="pcm_s16le", channels=1, sample_rate=16000,
                                 aec="off")).encode()
        packet = struct.pack("!IQ", 1, i * 500 + 499) + bytes(vision.RGB_BYTES) + struct.pack("!I", len(header)) + header
        sent += s.on_audio(vision.MAGIC + packet + bytes(16000))
        s._collect_face(grace=.5)
    s.end()
    return s, sent


@both
def test_a_session_sends_all_five_reactions_as_the_contract_has_them(profile):
    s, sent = session(profile, {r: rules.assisted_audio for r, rules in profile.rules().items()} | {"shout": 1.0},
                      profile.face_levels)
    opened = [m["event"] for m in s.log if m["event"]["phase"] == "OPEN"]
    assert sorted(e["reaction"]["type"] for e in opened) == sorted(REACTIONS)  # shout is not one of them
    assert not [errors for m in s.log if (errors := schema_errors(m))]
    for e in opened:
        rules = profile.rules(99_999)[e["reaction"]["type"]]
        assert e["source"]["model"] == f"{s.model.name}+{s.face_model.name}"
        assert e["source"]["config"] == rules.name and e["intensity"]["visual"] == rules.face_level
    scores = [m for m in sent if m["kind"] == "demo_scores"][-1]
    assert list(scores["scores"]) == list(REACTIONS) and scores["faces"] == profile.face_levels
    assert scores["smile"] == profile.face_levels["laugh"] and scores["laughter"] == profile.levels["laughter"][1]


@both
def test_a_session_opens_nothing_on_faces_alone(profile):
    assert not session(profile, dict.fromkeys(REACTIONS, 0.0), {"laugh": 1.0, "startled": 1.0})[0].log
    assert not session(profile, {r: rules.assisted_audio for r, rules in profile.rules().items()}, None)[0].log


# ---- the model folders ----------------------------------------------------------------------------------

def small(profile, monkeypatch, folder):
    """A profile with small stand-in files, all of them in ``folder``."""
    files = {}
    for name in profile.files:
        path = folder / name
        if name == "yamnet-head":
            (path / "variables").mkdir(parents=True)
            (path / "saved_model.pb").write_bytes(b"graph")
            (path / "variables/variables.index").write_bytes(b"index")
            files[name] = models.sha256_tree(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            files[name] = None if profile.files[name] is None else models.sha256_file(path)
    small = profiles.Profile(profile.name, profile.audio, profile.face, profile.levels, profile.face_levels, files)
    monkeypatch.setitem(PROFILES, profile.name, small)
    return small


@both
def test_a_wrong_or_missing_model_file_is_refused(profile, monkeypatch, tmp_path):
    p = small(profile, monkeypatch, tmp_path)
    p.check(tmp_path)
    for name, digest in p.files.items():
        if digest is None:
            continue
        path = tmp_path / name
        path = path / "saved_model.pb" if path.is_dir() else path
        kept = path.read_bytes()
        path.write_bytes(kept + b"x")
        with pytest.raises(ValueError, match="expected"):
            p.check(tmp_path)
        path.write_bytes(kept)
    path = tmp_path / [n for n in p.files if n != "yamnet-head"][0]
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        p.check(tmp_path)


def test_the_pinned_files_are_the_ones_that_were_measured():
    import sys

    sys.path.insert(0, str(ROOT / "server/tools"))
    import em11_compare as core
    import face_data as fd
    import model_folder

    pin = core.PINS["ast"]
    assert SERVER.files["ast/model.safetensors"] == pin["sha256"]
    assert all(f"/{pin['repo']}/resolve/{pin['revision']}/" in url for n, url in model_folder.PUBLIC.items() if n.startswith("ast/"))
    assert SERVER.files["yunet.onnx"] == fd.PINS["yunet"]["sha256"]
    assert model_folder.PUBLIC["yunet.onnx"] == fd.PINS["yunet"]["url"]
    assert DEVICE.files["face_landmarker.task"].startswith(fd.PINS["landmarker"]["sha256_start"])
    assert model_folder.PUBLIC["face_landmarker.task"] == fd.PINS["landmarker"]["url"]
    for r in REACTIONS:  # the fine-tuned YAMNet was trained and measured on these classes
        assert models.YAMNET_CLASSES[r] == core.CLASSES[r]


@both
def test_the_model_folder_is_put_together_from_downloads_and_notebook_outputs(profile, monkeypatch, tmp_path, capsys):
    import sys

    sys.path.insert(0, str(ROOT / "server/tools"))
    import model_folder

    made, out, web = tmp_path / "made", tmp_path / "out", tmp_path / "web"
    made.mkdir()
    p = small(profile, monkeypatch, made)
    web.mkdir()
    for name in model_folder.PUBLIC:
        if name in p.files:
            path = made / name
            path.rename(web / name.replace("/", "-"))
            monkeypatch.setitem(model_folder.PUBLIC, name, (web / name.replace("/", "-")).as_uri())
    old = tmp_path / "made/an-older-run"  # the same names, other files
    old.mkdir()
    for name, digest in p.files.items():
        if digest and name not in model_folder.PUBLIC and name != "yamnet-head":
            (old / name).write_bytes(b"another")
    if "yamnet-head" in p.files:  # the notebook gives it packed
        with tarfile.open(made / "yamnet-head.tar.gz", "w:gz") as tar:
            tar.add(made / "yamnet-head", "yamnet-head")
        import shutil
        shutil.rmtree(made / "yamnet-head")
    assert model_folder.main([profile.name, str(out), "--from", str(made)]) == 0
    p.check(out)
    assert not list(out.rglob("*.part")) and len(list(out.iterdir())) == len({n.split("/")[0] for n in p.files})
    capsys.readouterr()
    assert model_folder.main([profile.name, str(out)]) == 0  # nothing left to do
    assert capsys.readouterr().out.count("already there") == len(p.files)
    wrong = next(n for n, d in p.files.items() if d and n in model_folder.PUBLIC)
    (out / wrong).unlink()
    (web / wrong.replace("/", "-")).write_bytes(b"cut off")
    with pytest.raises(SystemExit, match="not the expected file"):
        model_folder.main([profile.name, str(out)])
    mine = next(n for n, d in p.files.items() if d and n not in model_folder.PUBLIC)
    (web / wrong.replace("/", "-")).write_bytes(wrong.encode())
    if not (out / mine).is_dir():
        (out / mine).unlink()
        with pytest.raises(SystemExit, match="none of the --from folders\n.*another version"):
            model_folder.main([profile.name, str(out), "--from", str(old)])


# ---- start options --------------------------------------------------------------------------------------

class App:
    made = None

    def __init__(self, model, config, **options):
        App.made = (model, config, options)

    async def run(self, host, port, *, unix_socket=None):
        pass


class Model:
    closed = False
    takes = inspect.signature(lambda *args, **options: None)

    def __init__(self, *args, **options):
        self.takes.bind(*args, **options)  # a call the real one refuses fails here too
        self.args, self.options, self.name, self.sha256 = args, options, "stand-in", hashlib.sha256().hexdigest()

    def close(self):
        self.closed = True


@pytest.fixture
def start(monkeypatch):
    for module, name in ((models, "AstModel"), (models, "YamnetModel"), (vision, "FaceWorker")):
        takes = inspect.signature(getattr(module, name))
        monkeypatch.setattr(module, name, type(name, (Model,), {"takes": takes}))
    import encore_server.server

    monkeypatch.setattr(encore_server.server, "EncoreServer", App)
    return lambda *options: command.main([str(o) for o in options])


def test_the_server_profile_runs_ast_and_convnext(start, monkeypatch, tmp_path, capsys):
    small(SERVER, monkeypatch, tmp_path)
    assert start("--profile", "server", "--models", tmp_path, "--ast-python", "/ast/python", "--ast-device", "cuda:0",
                 "--face-python", "/face/python", "--demo-quiet-ms", 5000) == 0
    sound, config, options = App.made
    assert type(sound).__name__ == "AstModel"
    assert sound.args == ("/ast/python", tmp_path / "ast", tmp_path / "ast-lora.safetensors", "cuda:0")
    face = options["face_model"]
    assert face.args == ("/face/python", tmp_path / "yunet.onnx", tmp_path / "convnext.onnx")
    assert face.options == {"kind": "convnext", "device": None}
    assert config == SERVER.config and options["rules"] == SERVER.rules(5000)
    assert sound.closed and face.closed
    said = capsys.readouterr().out
    assert "rolling fusion: scream >= 0.7 or scream >= 0.35 with startled >= 0.5 for 1 equivalent hops in 5 s; quiet 5000 ms" in said


def test_the_server_profile_can_require_convnext_on_the_gpu(start, monkeypatch, tmp_path):
    small(SERVER, monkeypatch, tmp_path)
    assert start("--profile", "server", "--models", tmp_path, "--ast-python", "/ast/python",
                 "--face-python", "/face/python", "--face-device", "cuda") == 0
    assert App.made[2]["face_model"].options == {"kind": "convnext", "device": "cuda"}


def test_the_device_profile_runs_the_fine_tuned_yamnet_and_without_a_face_only_sound(start, monkeypatch, tmp_path, capsys):
    small(DEVICE, monkeypatch, tmp_path)
    assert start("--profile", "device", "--models", tmp_path) == 0
    sound, config, options = App.made
    assert sound.options == {"handle": str(tmp_path / "yamnet-head"), "name": "yamnet-finetuned"}
    assert options["face_model"] is None and config == DEVICE.config
    assert "device-v1: applause >= 0.9" in capsys.readouterr().out
    assert start("--profile", "device", "--models", tmp_path, "--face-python", "/face/python") == 0
    face = App.made[2]["face_model"]
    assert face.args == ("/face/python", tmp_path / "face_landmarker.task", tmp_path / "mediapipe-head.json")
    assert face.options == {"kind": "network"}


def test_without_a_profile_the_start_options_work_as_before(start, capsys):
    assert start("--model", "yamnet", "--face-python", "/face/python", "--face-task", "face.task", "--smile-threshold", ".3",
                 "--demo-quiet-ms", 5000) == 0
    sound, config, options = App.made
    assert options["face_model"].args == ("/face/python", "face.task") and not options["face_model"].options
    assert options["rules"] == profiles.single(5000, .3) and config.name == "detector-v3"
    said = capsys.readouterr().out
    assert "rolling fusion: laughter >= 0.25 or laughter >= 0.1 with laugh >= 0.3 for 3 equivalent hops" in said
    assert "detector-v3: gasp >= 0.3" in said


@pytest.mark.parametrize("options, says", [
    (["--profile", "server"], "needs --models"),
    (["--profile", "server", "--models", "."], "needs --ast-python"),
    (["--profile", "device", "--models", ".", "--model", "yamnet"], "leave out"),
    (["--profile", "device", "--models", ".", "--smile-threshold", ".3"], "leave out"),
    (["--models", "."], "go with --profile"),
    (["--face-python", "python"], "supply both"),
    (["--model", "loudness", "--yamnet-path", "x"], "requires --model yamnet"),
    (["--profile", "device", "--models", "/nowhere"], "is missing"),
])
def test_options_that_do_not_go_together_are_refused(start, capsys, options, says):
    with pytest.raises(SystemExit) as stopped:
        start(*options)
    assert stopped.value.code == 2 and says in capsys.readouterr().err


def test_a_face_model_that_does_not_start_stops_the_sound_model(start, monkeypatch, tmp_path):
    small(SERVER, monkeypatch, tmp_path)
    made = []
    monkeypatch.setattr(models, "AstModel", lambda *a: made.append(Model()) or made[0])

    def broken(*args, **options):
        raise RuntimeError("no face model")

    monkeypatch.setattr(vision, "FaceWorker", broken)
    with pytest.raises(RuntimeError):
        PROFILES["server"].load(tmp_path, ast_python="p", face_python="p")
    assert made[0].closed


def test_the_client_knows_every_reaction():
    import importlib.util

    text = (ROOT / "client/encore_client/live.py").read_text()
    assert f"REACTIONS = {json.dumps(REACTIONS).replace('[', '(').replace(']', ')')}" in text
    page = (ROOT / "client/tab-demo/tab.js").read_text()
    assert all(f'{r}:"' in page for r in REACTIONS)
    assert importlib.util.find_spec("encore_server.profiles")
