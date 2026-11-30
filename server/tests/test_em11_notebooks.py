"""The Kaggle notebooks (server/tools/kaggle/*.ipynb) without Kaggle, GPUs or models.

A full notebook 2 to 6 run takes hours, so a mistake in its own code (a wrong flag, shard or file
name, or resume that reuses the wrong files) must show here, not on Kaggle. Notebooks 2 to 6 run
cell by cell: each command they give the tools goes through the tool's real argument parser and
writes a stand-in output; git, pip, GPUs and models are never touched. Kaggle keeps no output of a
version that ends in an error, so after the preflight a failed stage must not fail the notebook.
"""
import ast
import builtins
import hashlib
import io
import subprocess
import json
import os
import sys
import tarfile
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
KAGGLE = ROOT / "server/tools/kaggle"
TOOLS = ROOT / "server/tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import em11_ast  # noqa: E402
import em11_compare as core  # noqa: E402
import em11_finetune as ft  # noqa: E402
import face_convnext  # noqa: E402
import face_data  # noqa: E402
import face_eval  # noqa: E402
import face_head  # noqa: E402

CREATED = "2026-11-27T10:00:00+00:00"


NOTEBOOKS = ["em11-prepare.ipynb", "em11-compare.ipynb", "em11-finetune.ipynb", "em11-ast-finetune.ipynb",
             "em-face-convnext.ipynb", "em-face-mediapipe.ipynb"]


def code_cells(name):
    book = json.loads((KAGGLE / name).read_text())
    return ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_code_parses_and_defines_every_name_it_reads(name):
    tree = ast.parse("\n\n".join(code_cells(name)))
    defined = set(dir(builtins)) | {"display"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined |= {(a.asname or a.name).split(".")[0] for a in node.names}
    unknown = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)} - defined
    assert not unknown


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebooks_run_the_main_branch(name):
    # A feature branch is deleted once merged; Kaggle then cannot check it out.
    assert 'REF = "main"' in code_cells(name)[0]


def bank(path, variant, precision="fp32", created=CREATED, **meta):
    meta = {"variant": variant, "precision": precision, "limit": None, "rows": 3, "per_second": 1.0,
            "wall_seconds": 3, "data_created": created, **meta}
    np.savez(path, keys=np.array(["k1", "k2", "k3"]), scores=np.zeros((3, 6), np.float32), meta=json.dumps(meta))


class Stand:
    """Stand-ins for the commands notebook 2 runs, recording what the tool was asked to do. A command
    whose output file is named in ``fail`` fails, as a crashing stage would."""

    def __init__(self, monkeypatch, fail=()):
        self.ran, self.fail = [], set(fail)
        fake = types.ModuleType("fake")
        fake.main = self._handle
        for module in ("em11_compare_models", "em11_compare_analysis"):
            monkeypatch.setitem(sys.modules, module, fake)
        monkeypatch.setattr(core, "preflight", lambda m, n: ({"eval": {"groups": {}}, "dev": {"groups": {}}}, {}))

    def tool(self, argv):
        """Run one tool command; False if it fails."""
        argv = [str(a) for a in argv]
        if "--out" in argv and Path(argv[argv.index("--out") + 1]).stem in self.fail:
            self.ran.append(("failed", Path(argv[argv.index("--out") + 1]).stem))
            return False
        assert core.main(argv) == 0
        if argv[0] == "preflight":
            self.ran.append(("preflight",))
        return True

    def _handle(self, a):
        if a.cmd == "score":
            i, n = map(int, a.shard.split("/"))
            assert 0 <= i < n, f"{a.out.name}: shard {a.shard}"
            assert a.device == "cpu" or int(a.device.split(":")[1]) < 2, a.device
            for f in a.skip:
                assert f.exists(), f"{a.out.name}: --skip {f.name} is not scored yet"
            bank(a.out, a.model, a.precision)
            self.ran.append(("score", a.out.name, bool(a.selection)))
        elif a.cmd == "timing":
            a.out.write_text("{}")
            self.ran.append(("timing", a.out.name))
        elif a.cmd == "analyze":
            for spec in a.bank + a.check:
                for f in spec.split("=", 1)[1].split(","):
                    assert Path(f).exists(), f"analyze reads {f}, which no stage wrote"
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / "report.md").write_text("# report\n")
            self.ran.append(("analyze", len(a.bank), bool(a.sanity), bool(a.selection)))
        elif a.cmd == "sanity":
            a.out.write_text("{}")
            self.ran.append(("sanity",))
        return 0

    def sh(self, *cmd, check=True, cwd=None, tail=None):
        cmd = [str(c) for c in cmd]
        if cmd[0] == "tar":
            with tarfile.open(cmd[2]) as t:
                t.extractall(cmd[4], filter="data")
        elif len(cmd) > 1 and cmd[1].endswith("em11_compare.py") and not self.tool(cmd[2:]) and check:
            raise subprocess.CalledProcessError(1, cmd)
        return 0

    @staticmethod
    def out(*cmd, cwd=None):
        text = " ".join(map(str, cmd))
        if "rev-parse" in text:
            return "f" * 40
        if "device_count" in text:
            return "2"
        if "PINS" in text:
            return json.dumps(core.PINS)
        if str(cmd[0]) == "sha256sum":
            return core.PINS["ast"]["sha256"] + "  file"
        raise AssertionError(f"unexpected command: {text}")

    def popen(self, cmd, stdout=None, stderr=None, cwd=None):
        code = 0 if self.tool(cmd[2:]) else 1
        stdout.write("done\n" if not code else "RuntimeError: stand-in failure\n")
        stdout.flush()
        return types.SimpleNamespace(returncode=code, poll=lambda: code, terminate=lambda: None)


FINISHED = ["yamnet", "pad10s-fp32-0", "pad10s-fp32-1", "pad10s-fp16-0", "pad10s-fp16-1", "cut1s-0", "cut1s-1"]


def run_notebook(tmp_path, monkeypatch, fail=(), earlier=True):
    """Run em11-compare.ipynb cell by cell with stand-ins; with ``earlier``, the output of a run in which
    every stage but ast-clip finished is attached. Returns the notebook's names, the stand-ins and the
    Kaggle working folder."""
    places = {p: tmp_path / Path(p).name for p in ("/kaggle/working", "/kaggle/input", "/tmp/encoremoment",
                                                   "/tmp/em11-data", "/tmp/ast", "/tmp/preflight", "/tmp/sanity")}
    for p in places.values():
        p.mkdir()
    manifest = {"limit": None, "files": {"x": 1}, "created": CREATED, "checks": {"copy_used": True}, "selection": {}}
    prepared = tmp_path / "input/notebooks/me/prepare"
    prepared.mkdir(parents=True)
    with tarfile.open(prepared / "em11-data.tar", "w") as t:
        for name, text in (("manifest.json", json.dumps(manifest)), ("verify-report.md", "ok\n"),
                           ("code.json", json.dumps({"repo": "https://example.invalid/repo.git", "commit": "c"}))):
            info = tarfile.TarInfo(f"em11-data/{name}")
            info.size = len(text.encode())
            t.addfile(info, io.BytesIO(text.encode()))
    if earlier:
        folder = tmp_path / "input/notebooks/me/compare/banks"
        folder.mkdir(parents=True)
        for name in FINISHED:
            bank(folder / f"{name}.npz", "ast")
        bank(folder / "clip-0.npz", "ast-clip", created="another prepare run")
        bank(folder / "clip-1.npz", "ast-clip", selection="/tmp/preflight/selection.json")

    stand = Stand(monkeypatch, fail)
    for var in ("TF_CPP_MIN_LOG_LEVEL", "TFHUB_CACHE_DIR"):  # the notebook sets these; put them back after
        monkeypatch.setenv(var, "")
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(Markdown=str, display=lambda *a: None))
    ns = {"__name__": "__main__"}
    for i, code in enumerate(code_cells("em11-compare.ipynb")):
        for a, b in places.items():
            code = code.replace(a, str(b))
        exec(compile(code, f"cell {i}", "exec"), ns)
        if "def parallel" in code:
            ns.update(sh=stand.sh, out=stand.out, venv=lambda name, requirements: f"/venv-{name}/bin/python",
                      subprocess=types.SimpleNamespace(Popen=stand.popen, STDOUT=-2, CalledProcessError=subprocess.CalledProcessError),
                      time=types.SimpleNamespace(time=time.time, sleep=lambda s: None))
    return ns, stand, places["/kaggle/working"]


def test_compare_notebook_preflights_then_reuses_an_earlier_runs_scores(tmp_path, monkeypatch, capsys):
    ns, stand, work = run_notebook(tmp_path, monkeypatch)

    assert sorted(ns["REUSED"]) == sorted(f"{n}.npz" for n in FINISHED)
    log = capsys.readouterr().out
    assert log.index("PREFLIGHT PASSED") < log.index("started clip-0")
    assert all(f"{n}: kept from an earlier run" in log for n in FINISHED)

    order = [r[0] for r in stand.ran]
    preflight = stand.ran[:order.index("analyze") + 1]
    assert preflight[0] == ("preflight",)
    assert {r[1] for r in preflight if r[0] == "score"} == {
        "yamnet.npz", "pad10s-fp32.npz", "pad10s-fp16.npz", "cut1s.npz", "clip.npz", "pad10s-fp16-sample.npz"}
    assert all(r[2] for r in preflight if r[0] == "score")
    assert preflight[-1] == ("analyze", 4, False, True)
    main = stand.ran[len(preflight):]
    assert [r[1] for r in main if r[0] == "score"] == ["clip-0.npz", "clip-1.npz", "pad10s-fp16-sample.npz"]
    assert ("sanity",) in main and main[-1] == ("analyze", 4, True, False)
    assert (work / "results/report.md").exists()
    assert json.loads((work / "results/run.json").read_text())["complete"] is True
    assert "RUN COMPLETE" in log and "RUN INCOMPLETE" not in log


@pytest.mark.parametrize("fail, earlier, failed, scored", [
    # whole clips fail on one GPU: the other GPU's share, the fp16 sample and the timings still run
    (["clip-1", "cut1s-t4"], True, {"clip-1": "exit 1", "timing cut1s-t4": "CalledProcessError",
                                    "analyze": "not run: needs clip-1.npz"},
     ["clip-0.npz", "pad10s-fp16-sample.npz"]),
    # a fresh run whose full-precision share fails: the half-precision stage that skips its windows waits
    (["pad10s-fp32-0"], False, {"pad10s-fp32-0": "exit 1", "pad10s-fp16-0": "not run: needs pad10s-fp32-0.npz",
                                "pad10s-fp16-1": "not run: needs pad10s-fp32-0.npz", "analyze": "not run: needs"},
     ["clip-0.npz", "clip-1.npz", "cut1s-0.npz", "cut1s-1.npz", "yamnet.npz", "pad10s-fp32-1.npz",
      "pad10s-fp16-sample.npz"]),
])
def test_a_stage_that_fails_after_the_preflight_still_lets_the_notebook_finish(
        tmp_path, monkeypatch, capsys, fail, earlier, failed, scored):
    ns, stand, work = run_notebook(tmp_path, monkeypatch, fail=fail, earlier=earlier)  # no exception: Kaggle keeps the output

    assert set(ns["FAILED"]) == set(failed)
    assert all(ns["FAILED"][name].startswith(why) for name, why in failed.items())
    after = stand.ran[[r[0] for r in stand.ran].index("analyze") + 1:]  # the preflight passed
    assert [r[1] for r in after if r[0] == "score"] == scored
    assert not any(r[0] == "analyze" for r in after)
    assert sorted(f.name for f in (work / "banks").glob("*.npz")) == sorted(
        scored + ([f"{n}.npz" for n in FINISHED] if earlier else []))
    run = json.loads((work / "results/run.json").read_text())
    assert run["complete"] is False and set(run["failed"]) == set(failed)
    assert "RUN INCOMPLETE" in capsys.readouterr().out
    assert (work / "results/verify-report.md").exists()


def test_a_failure_in_the_preflight_stops_the_notebook_before_any_long_stage(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="preflight-clip failed"):
        run_notebook(tmp_path, monkeypatch, fail=["clip"])


# ---- notebook 3: fine-tuning -----------------------------------------------------------------

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


FOLDS_SHA = "the folds of this run"


def model(path, created=CREATED, extra=True, **meta):
    """A stand-in weights file with the .json train writes beside it."""
    path.write_bytes(f"weights {path.name} {meta}".encode())
    meta = {"data_created": created, "selection": None, "extra": {"clips": 9} if extra else None, "folds": 5,
            "folds_sha256": FOLDS_SHA, "fold": path.stem.rpartition("-")[2].replace("final", "all"), "epochs_from": {}, "weights_sha256": sha(path), "best_epoch": 2, "best_val_map": 0.6, "history": [{"val_map": 0.5}],
            "train_clips": 10, "seconds": 1, **meta}
    path.with_suffix(".json").write_text(json.dumps(meta))


class FinetuneStand(Stand):
    """Notebook 3's commands: em11_finetune.py through its real argument parser, and the fine-tuned
    scorer through em11_compare's; every output is a stand-in."""

    def __init__(self, monkeypatch, fail=()):
        super().__init__(monkeypatch, fail)
        for name in ft.COMMANDS:
            monkeypatch.setitem(ft.COMMANDS, name, getattr(self, f"_{name}"))

    def finetune(self, argv):
        argv = [str(a) for a in argv]
        if "--out" in argv and Path(argv[argv.index("--out") + 1]).stem in self.fail:
            self.ran.append(("failed", Path(argv[argv.index("--out") + 1]).stem))
            return False
        assert ft.main(argv) == 0
        return True

    def _code(self, a):
        a.out.mkdir(parents=True, exist_ok=True)
        self.ran.append(("code",))

    def _check(self, a):
        a.out.write_text('{"passed": true}')
        self.ran.append(("check",))
        return {"passed": True}

    def _extra(self, a):
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "manifest.json").write_text(json.dumps({"created": CREATED, "positives": {}, "failed": {}, "seconds": 1,
                                                        "files": {"dev/1": {}}}))
        self.ran.append(("extra", a.limit))
        return {"files": {"dev/1": {}}}

    def _fsd50k(self, a):
        (a.out / "FSD50K.ground_truth").mkdir(parents=True)
        (a.out / "FSD50K.metadata.zip").write_text("")
        self.ran.append(("fsd50k",))

    def _uploaders(self, a):
        assert a.zip is None or a.zip.exists(), "uploaders --zip points at no fetched file"
        a.out.write_text('{"uploader": {}}')
        self.ran.append(("uploaders",))

    def _folds(self, a):
        assert a.uploaders.exists(), "the folds need the uploaders"
        a.out.mkdir(parents=True, exist_ok=True)
        for k in range(a.folds):
            (a.out / f"fold-{k}.json").write_text("{}")
        (a.out / "summary.json").write_text(json.dumps({"sha256": FOLDS_SHA}))
        self.ran.append(("folds", a.folds, bool(a.selection)))

    def _train(self, a):
        assert a.device.startswith("cuda:") and int(a.device.split(":")[1]) < 2, a.device
        assert a.uploaders.exists()
        if a.extra:
            assert (a.extra / "manifest.json").exists(), "train --extra points at no fetched clips"
        epochs, of = ft.epoch_plan(a.variant, a.epochs, a.epochs_from)
        model(a.out, selection=str(a.selection) if a.selection else None, extra=bool(a.extra), folds=a.folds,
              fold="all" if a.all else a.fold, epochs_from=of)
        self.ran.append(("train", a.out.stem, a.folds, a.epochs, bool(a.extra)))

    def _export(self, a):
        assert a.weights.exists(), f"exported weights no stage wrote: {a.weights}"
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "saved_model.pb").write_text("")
        a.report.write_text("{}")
        self.ran.append(("export", a.weights.stem, a.out.name, a.report.name, a.windows))
        return {"passed": True}

    def _handle(self, a):
        if a.cmd == "score" and a.model == "yamnet-ft":
            assert a.code is not None
            weights = [Path(w) for w in str(a.weights).split(",")]
            assert all(w.exists() for w in weights), f"{a.out.name}: scored with weights no stage wrote"
            assert int(a.device.split(":")[1]) < 2, a.device
            bank(a.out, a.model, selection=str(a.selection) if a.selection else None, sets=a.sets.split(","),
                 scorer={"weights": [{"file": w.name, "sha256": sha(w)} for w in weights]})
            self.ran.append(("score", a.out.name, [w.stem for w in weights], a.selection.name if a.selection else None))
            return 0
        if a.cmd == "score":
            bank(a.out, a.model, selection=str(a.selection) if a.selection else None, sets=a.sets.split(","))
            self.ran.append(("score", a.out.name, None, a.selection.name if a.selection else None))
            return 0
        if a.cmd == "analyze":
            for spec in (*a.bank, *a.single):
                assert all(Path(f).exists() for f in spec.split("=", 1)[1].split(",")), spec
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / "report.md").write_text("# report\n")
            stems = lambda specs: {s.split("=")[0]: [Path(f).stem for f in s.split("=", 1)[1].split(",")] for s in specs}  # noqa: E731
            self.clean_only = getattr(self, "clean_only", []) + [a.clean_only]
            self.ran.append(("analyze", stems(a.bank), bool(a.selection), stems(a.single)))
            return 0
        return super()._handle(a)

    def sh(self, *cmd, check=True, cwd=None, tail=None):
        cmd = [str(c) for c in cmd]
        if cmd[:2] == ["tar", "-czf"]:
            with tarfile.open(cmd[2], "w:gz") as t:
                t.add(Path(cmd[4]) / cmd[5], cmd[5])
            return 0
        if len(cmd) > 1 and cmd[1].endswith("em11_finetune.py"):
            if not self.finetune(cmd[2:]) and check:
                raise subprocess.CalledProcessError(1, cmd)
            return 0
        return super().sh(*cmd, check=check, cwd=cwd, tail=tail)

    @staticmethod
    def out(*cmd, cwd=None):
        if "list_physical_devices" in " ".join(map(str, cmd)):
            return "2"
        return Stand.out(*cmd, cwd=cwd)

    def popen(self, cmd, stdout=None, stderr=None, cwd=None):
        if not str(cmd[1]).endswith("em11_finetune.py"):
            return super().popen(cmd, stdout, stderr, cwd)
        code = 0 if self.finetune(cmd[2:]) else 1
        stdout.write("done\n" if not code else "RuntimeError: stand-in failure\n")
        stdout.flush()
        return types.SimpleNamespace(returncode=code, poll=lambda: code, terminate=lambda: None)


VARIANTS = ("head", "full")
TUNED_BANKS = [f"{v}-{part}" for v in VARIANTS
               for part in ("eval-0", "eval-1", *(f"{p}-{k}" for p in ("dev", "single") for k in range(5)))]


def run_finetune(tmp_path, monkeypatch, fail=(), earlier=None):
    """Run em11-finetune.ipynb cell by cell with stand-ins; ``earlier(folder)`` fills an attached output
    of an earlier run. Returns the notebook's names, the stand-ins and the Kaggle working folder."""
    places = {p: tmp_path / Path(p).name for p in ("/kaggle/working", "/kaggle/input", "/tmp/encoremoment", "/tmp/em11-data",
                                                   "/tmp/yamnet-code", "/tmp/em11-extra-tmp", "/tmp/em11-extra",
                                                   "/tmp/preflight", "/tmp/em11-export")}
    for p in places.values():
        p.mkdir()
    places["/tmp/em11-uploaders.json"] = tmp_path / "em11-uploaders.json"
    manifest = {"limit": None, "files": {"x": 1}, "created": CREATED, "checks": {"copy_used": True}, "selection": {}}
    prepared = tmp_path / "input/notebooks/me/prepare"
    prepared.mkdir(parents=True)
    with tarfile.open(prepared / "em11-data.tar", "w") as t:
        for name, text in (("manifest.json", json.dumps(manifest)), ("verify-report.md", "ok\n"),
                           ("code.json", json.dumps({"repo": "https://example.invalid/repo.git", "commit": "c"}))):
            info = tarfile.TarInfo(f"em11-data/{name}")
            info.size = len(text.encode())
            t.addfile(info, io.BytesIO(text.encode()))
    if earlier:
        earlier(tmp_path / "input/notebooks/me/finetune")

    stand = FinetuneStand(monkeypatch, fail)
    for var in ("TF_CPP_MIN_LOG_LEVEL", "TFHUB_CACHE_DIR"):
        monkeypatch.setenv(var, "")
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(Markdown=str, display=lambda *a: None))
    ns = {"__name__": "__main__"}
    for i, code in enumerate(code_cells("em11-finetune.ipynb")):
        for a, b in places.items():
            code = code.replace(a, str(b))
        exec(compile(code, f"cell {i}", "exec"), ns)
        if "def on_gpus" in code:
            ns.update(sh=stand.sh, out=stand.out, venv=lambda name, requirements: f"/venv-{name}/bin/python",
                      subprocess=types.SimpleNamespace(Popen=stand.popen, STDOUT=-2, CalledProcessError=subprocess.CalledProcessError),
                      time=types.SimpleNamespace(time=time.time, sleep=lambda s: None))
    return ns, stand, places["/kaggle/working"]


def split_run(stand):
    """The preflight's commands and the long run's: the preflight's analysis is its last command."""
    end = next(i for i, r in enumerate(stand.ran) if r[0] == "analyze")
    return stand.ran[:end + 1], stand.ran[end + 1:]


def test_finetune_notebook_checks_and_preflights_then_trains_scores_and_compares(tmp_path, monkeypatch, capsys):
    ns, stand, work = run_finetune(tmp_path, monkeypatch)

    log = capsys.readouterr().out
    assert log.index("PREFLIGHT PASSED") < log.index("started yamnet\n")
    assert stand.ran[:4] == [("code",), ("uploaders",), ("folds", 5, False), ("check",)]
    assert (work / "results/check.json").exists() and (work / "results/folds.json").exists()
    preflight, main = split_run(stand)
    assert ("extra", 4) in preflight and ("folds", 2, True) in preflight
    assert sorted(r[1:] for r in preflight if r[0] == "train") == sorted(
        (f"{v}-{k}", 2, 1, True) for v in VARIANTS for k in (0, 1, "final"))
    assert sorted(r[1:] for r in preflight if r[0] == "export") == sorted(
        (f"{v}-final", f"yamnet-{v}", f"export-{v}.json", 20) for v in VARIANTS)
    assert {r[1]: (r[2], r[3]) for r in preflight if r[0] == "score"} == {
        "yamnet.npz": (None, "selection.json"),
        **{f"{v}-eval-0.npz": ([f"{v}-final"], "selection.json") for v in VARIANTS},
        **{f"{v}-dev-{k}.npz": ([f"{v}-{k}"], f"fold-{k}.json") for v in VARIANTS for k in range(2)},
        **{f"{v}-single-{k}.npz": ([f"{v}-{k}"], "selection.json") for v in VARIANTS for k in range(2)}}
    assert [r for r in preflight if r[0] == "analyze"] == [("analyze", {
        "yamnet": ["yamnet"], **{f"yamnet-{v}": [f"{v}-eval-0", f"{v}-dev-0", f"{v}-dev-1"] for v in VARIANTS}}, True,
        {f"yamnet-{v}": [f"{v}-single-0", f"{v}-single-1"] for v in VARIANTS})]

    assert ("extra", None) in main
    assert sorted(r[1:] for r in main if r[0] == "train") == sorted(
        [(f"{v}-{k}", 5, ns["EPOCHS"][v], True) for v in VARIANTS for k in range(5)]
        + [(f"{v}-final", 5, None, True) for v in VARIANTS])
    order = [r[1] for r in main if r[0] == "train"]
    assert set(order[-2:]) == {"head-final", "full-final"}  # after the fold models, whose epochs they train for
    final = json.loads((work / "models/full-final.json").read_text())
    assert final["fold"] == "all" and set(final["epochs_from"]) == {f"full-{k}" for k in range(5)}
    assert sorted(r[1:] for r in main if r[0] == "export") == sorted(
        (f"{v}-final", f"yamnet-{v}", f"export-{v}.json", 200) for v in VARIANTS)
    for v in VARIANTS:
        with tarfile.open(work / f"export/yamnet-{v}.tar.gz") as t:
            assert f"yamnet-{v}/saved_model.pb" in t.getnames()
    assert {r[1]: (r[2], r[3]) for r in main if r[0] == "score"} == {
        "yamnet.npz": (None, None),
        **{f"{v}-eval-{g}.npz": ([f"{v}-final"], None) for v in VARIANTS for g in range(2)},
        **{f"{v}-dev-{k}.npz": ([f"{v}-{k}"], f"fold-{k}.json") for v in VARIANTS for k in range(5)},
        **{f"{v}-single-{k}.npz": ([f"{v}-{k}"], None) for v in VARIANTS for k in range(5)}}
    assert main[-1] == ("analyze", {"yamnet": ["yamnet"], **{
        f"yamnet-{v}": [f"{v}-eval-0", f"{v}-eval-1", *(f"{v}-dev-{k}" for k in range(5))] for v in VARIANTS}}, False,
        {f"yamnet-{v}": [f"{v}-single-{k}" for k in range(5)] for v in VARIANTS})
    for f in (work / "banks").glob("*-single-*.npz"):
        with np.load(f) as z:  # the eval clips played alone: no mixes, no dev clips
            assert json.loads(str(z["meta"]))["sets"] == ["curated", "everyday"]
    models = {f"{v}-{k}" for v in VARIANTS for k in (0, 1, 2, 3, 4, "final")}
    assert {f.stem for f in (work / "models").glob("*.h5")} == models
    assert set(json.loads((work / "results/training.json").read_text())) == models
    assert "full-final: 2 epochs on 10 training clips" in log
    assert json.loads((work / "results/run.json").read_text())["complete"] is True
    assert "RUN COMPLETE" in log and "RUN INCOMPLETE" not in log


def test_finetune_notebook_reuses_only_models_and_scores_that_belong_together(tmp_path, monkeypatch, capsys):
    def earlier(folder):
        for d in ("models", "banks", "timing"):
            (folder / d).mkdir(parents=True)
        for v in VARIANTS:
            for k in range(5):  # full-3 was a preflight model: never reused
                model(folder / "models" / f"{v}-{k}.h5", selection="/tmp/preflight/selection.json" if (v, k) == ("full", 3) else None)
        model(folder / "models/head-9.h5", created="another prepare run")
        shas = lambda v: {f"{v}-{k}": {"best_epoch": 2, "weights_sha256": sha(folder / f"models/{v}-{k}.h5")} for k in range(5)}  # noqa: E731
        model(folder / "models/head-final.h5", epochs_from=shas("head"))
        model(folder / "models/full-final.h5", epochs_from=shas("full"))  # full-3 is trained again, so this one is too
        bank(folder / "banks/yamnet.npz", "yamnet", sets=list(core.SETS))  # as notebook 2 writes it
        bank(folder / "banks/pad10s-fp32-0.npz", "ast-pad10s")  # notebook 2's AST: not this notebook's
        heads = [folder / "models" / f"head-{k}.h5" for k in range(5)]
        weights = lambda files: {"weights": [{"file": f.name, "sha256": sha(f)} for f in files]}  # noqa: E731
        bank(folder / "banks/head-eval-0.npz", "yamnet-ft", scorer=weights([folder / "models/head-final.h5"]))
        bank(folder / "banks/head-eval-1.npz", "yamnet-ft", scorer=weights(heads))  # the average of the fold models, as before
        bank(folder / "banks/head-dev-1.npz", "yamnet-ft", scorer=weights(heads[1:2]), selection="/kaggle/working/folds/fold-1.json")
        bank(folder / "banks/head-dev-2.npz", "yamnet-ft", scorer=weights(heads[1:2]),  # the wrong fold's model
             selection="/kaggle/working/folds/fold-2.json")
        bank(folder / "banks/full-dev-3.npz", "yamnet-ft", scorer=weights([folder / "models/full-3.h5"]),
             selection="/kaggle/working/folds/fold-3.json")
        single = ["curated", "everyday"]
        bank(folder / "banks/head-single-0.npz", "yamnet-ft", scorer=weights(heads[:1]), sets=single)
        bank(folder / "banks/head-single-1.npz", "yamnet-ft", scorer=weights(heads[:1]), sets=single)  # another fold's model
        bank(folder / "banks/head-single-2.npz", "yamnet-ft", scorer=weights(heads[2:3]), sets=["curated"])  # other clips
        bank(folder / "banks/head-single-3.npz", "yamnet-ft", scorer=weights(heads[3:4]), sets=single,
             selection="/kaggle/working/preflight/selection.json")  # the preflight's
        (folder / "timing/yamnet-cpu2.json").write_text("{}")

    ns, stand, work = run_finetune(tmp_path, monkeypatch, earlier=earlier)

    assert set(ns["REUSED"]) == ({f"{v}-{k}.h5" for v in VARIANTS for k in range(5)} - {"full-3.h5"}) | {"head-final.h5"} | {
        "yamnet.npz", "head-eval-0.npz", "head-dev-1.npz", "head-single-0.npz", "yamnet-cpu2.json"}
    _, main = split_run(stand)
    assert [r[1] for r in main if r[0] == "train"] == ["full-3", "full-final"] and ("extra", None) in main
    assert sorted(r[1] for r in main if r[0] == "score") == sorted(
        f"{b}.npz" for b in TUNED_BANKS if b not in ("head-eval-0", "head-dev-1", "head-single-0"))
    assert not any(r[0] == "timing" for r in main)
    assert main[-1][0] == "analyze" and json.loads((work / "results/run.json").read_text())["complete"] is True
    log = capsys.readouterr().out
    assert "yamnet: kept from an earlier run" in log and "train-head-0: kept from an earlier run" in log


def test_finetune_notebook_reuses_no_model_of_other_folds(tmp_path, monkeypatch):
    def earlier(folder):  # an output of a run before the uploader-separate folds
        (folder / "models").mkdir(parents=True)
        (folder / "banks").mkdir()
        for v in VARIANTS:
            for k in range(5):
                model(folder / "models" / f"{v}-{k}.h5", folds_sha256=None)
        bank(folder / "banks/yamnet.npz", "yamnet", sets=list(core.SETS))
        bank(folder / "banks/head-dev-0.npz", "yamnet-ft", selection="/kaggle/working/folds/fold-0.json",
             scorer={"weights": [{"file": "head-0.h5", "sha256": sha(folder / "models/head-0.h5")}]})

    ns, stand, work = run_finetune(tmp_path, monkeypatch, earlier=earlier)
    assert ns["REUSED"] == ["yamnet.npz"]
    _, main = split_run(stand)
    assert len([r for r in main if r[0] == "train"]) == 12 and main[-1][0] == "analyze"


@pytest.mark.parametrize("fail, failed, without_extra", [
    # one fold fails: that variant has no final model, and so no eval scores; the other variant is compared
    (["head-2"], {"train-head-2": "exit 1", "train-head-final": "not run: needs head-2.h5",
                  "head-eval-0": "not run: needs head-final.h5", "head-eval-1": "not run: needs head-final.h5",
                  "head-dev-2": "not run: needs head-2.h5", "head-single-2": "not run: needs head-2.h5",
                  "export yamnet-head": "not run: needs head-final.h5", "analyze yamnet-head": "left out: needs"}, False),
    # one fold's model alone cannot score the eval clips: that variant is still compared, without the check
    (["full-single-4"], {"full-single-4": "exit 1"}, False),
    # the extra clips cannot be fetched: training goes on without them, and the run says so
    (["em11-extra"], {"extra": "CalledProcessError"}, True),
])
def test_a_finetune_stage_that_fails_after_the_preflight_still_lets_the_notebook_finish(
        tmp_path, monkeypatch, capsys, fail, failed, without_extra):
    ns, stand, work = run_finetune(tmp_path, monkeypatch, fail=fail)  # no exception: Kaggle keeps the output

    assert set(ns["FAILED"]) == set(failed)
    assert all(ns["FAILED"][name].startswith(why) for name, why in failed.items())
    _, main = split_run(stand)
    assert all(r[4] is not without_extra for r in main if r[0] == "train")
    assert main[-1][0] == "analyze" and ("yamnet-head" in main[-1][1]) is ("head-2" not in fail)
    assert set(main[-1][3]) == {"yamnet-head", "yamnet-full"} - (
        {"yamnet-head"} if "head-2" in fail else {"yamnet-full"} if "full-single-4" in fail else set())
    run = json.loads((work / "results/run.json").read_text())
    assert run["complete"] is False and set(run["failed"]) == set(failed)
    assert "RUN INCOMPLETE" in capsys.readouterr().out


def test_a_finetune_preflight_failure_stops_the_notebook_before_any_long_stage(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="preflight-train-head-1 failed"):
        run_finetune(tmp_path, monkeypatch, fail=["head-1"])


# ---- notebook 4: AST with LoRA -----------------------------------------------------------------

class AstStand(FinetuneStand):
    """Notebook 4's commands: em11_ast.py through its real argument parser, and the LoRA scorer through
    em11_compare's; every output is a stand-in. ``sources`` fail inside ``added``, which still succeeds."""

    def __init__(self, monkeypatch, fail=(), sources=()):
        super().__init__(monkeypatch, fail)
        self.sources = sources
        for name in em11_ast.COMMANDS:
            monkeypatch.setitem(em11_ast.COMMANDS, name, getattr(self, f"_ast_{name}"))

    def ast_tool(self, argv):
        argv = [str(a) for a in argv]
        stem = Path(argv[argv.index("--out") + 1]).stem
        if stem in self.fail:
            self.ran.append(("failed", stem))
            return False
        assert em11_ast.main(argv) == 0
        return True

    def _ast_added(self, a):
        failed = {s: "RuntimeError: the link changed" for s in self.sources}
        if not os.environ.get(a.key_env):
            failed["freesound"] = "RuntimeError: no Freesound key (FREESOUND_KEY is not set)"
        assert all((a.tmp / f).exists() for f in self.kept()), "the preflight's downloads were not kept"
        assert a.labels.is_dir() and a.zip.exists(), "every stage reads the FSD50K files fetched at the start"
        if a.keep_downloads:
            a.tmp.mkdir(parents=True, exist_ok=True)
            (a.tmp / "vocalsound_16k.zip").write_text("")
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "manifest.json").write_text(json.dumps({
            "created": CREATED, "files": {}, "credits": {}, "failed": failed, "seconds": 1,
            "sources": {s: {"used": 2, "failed": {}} for s in em11_ast.SOURCES if s not in failed}}))
        self.ran.append(("added", a.limit, a.tmp.name, a.keep_downloads))

    def kept(self):
        return ["vocalsound_16k.zip"] if any(r[0] == "added" for r in self.ran) else []

    def _extra(self, a):
        assert a.labels.is_dir(), "every stage reads the FSD50K files fetched at the start"
        return super()._extra(a)

    def _ast_train(self, a):
        assert a.batch is None, "the preflight must train with the batch size of the long run"
        assert a.device.startswith("cuda:") and int(a.device.split(":")[1]) < 2, a.device
        assert a.uploaders.exists()
        extra = bool(a.extra and json.loads((a.extra / "manifest.json").read_text()))
        added = json.loads((a.added / "manifest.json").read_text()) if a.added else None
        lora(a.out, selection=str(a.selection) if a.selection else None, extra={"clips": 9} if extra else None, folds=a.folds,
             fold=a.fold, epochs=a.epochs, added=added)
        self.ran.append(("train", a.out.stem, a.fold, a.folds, a.epochs, extra, added is not None))

    def _handle(self, a):
        if a.cmd != "score":
            return super()._handle(a)
        assert int(a.device.split(":")[1]) < 2, a.device
        i, n = map(int, a.shard.split("/"))
        assert 0 <= i < n
        scorer = {}
        if a.model == "ast-lora":
            assert a.adapter.exists(), f"{a.out.name}: scored with adapters no stage wrote"
            scorer = {"adapter_sha256": sha(a.adapter)}
        bank(a.out, a.model, selection=str(a.selection) if a.selection else None, sets=a.sets.split(","), shard=a.shard, scorer=scorer)
        self.ran.append(("score", a.out.name, a.model, a.sets, a.shard, a.selection.name if a.selection else None))
        return 0

    def sh(self, *cmd, check=True, cwd=None, tail=None):
        cmd = [str(c) for c in cmd]
        assert not any("secret-key" in c for c in cmd), "the Freesound key must not be on a command line"
        if len(cmd) > 1 and cmd[1].endswith("em11_ast.py"):
            if not self.ast_tool(cmd[2:]) and check:
                raise subprocess.CalledProcessError(1, cmd)
            return 0
        return super().sh(*cmd, check=check, cwd=cwd, tail=tail)

    out = staticmethod(Stand.out)

    def popen(self, cmd, stdout=None, stderr=None, cwd=None):
        if not str(cmd[1]).endswith("em11_ast.py"):
            return super().popen(cmd, stdout, stderr, cwd)
        code = 0 if self.ast_tool(cmd[2:]) else 1
        stdout.write("done\n" if not code else "RuntimeError: stand-in failure\n")
        stdout.flush()
        return types.SimpleNamespace(returncode=code, poll=lambda: code, terminate=lambda: None)


def lora(path, epochs=4, fold=0, added=None, **meta):
    """Stand-in adapters with the .json em11_ast.py train writes beside them."""
    model(path, fold=fold, history=[{"val_map": 0.5}] * (epochs + 1), added=added, trainable=225_798,
          train_positives={"gasp": 7}, **meta)


ALL_ADDED = {"sources": {s: {} for s in em11_ast.SOURCES}, "failed": {}}


def finetune_output(folder, final=True):
    """The output of a finished notebook 3 run, as notebook 4 needs it; not ``final``: its first run, whose eval scores
    are the average of the fold models."""
    for d in ("banks", "timing"):
        (folder / d).mkdir(parents=True)
    bank(folder / "banks/yamnet.npz", "yamnet", sets=list(core.SETS), shard="0/1")
    for g in range(2):
        bank(folder / f"banks/head-eval-{g}.npz", "yamnet-ft", sets=["curated", "mixed", "everyday"], shard=f"{g}/2",
             scorer={"model": "yamnet-ft:head-final" if final else "yamnet-ft:head-0+head-1+head-2+head-3+head-4"})
    for k in range(5):
        bank(folder / f"banks/head-dev-{k}.npz", "yamnet-ft", sets=["dev"], shard="0/1", selection=f"/kaggle/working/folds/fold-{k}.json",
             scorer={"model": f"yamnet-ft:head-{k}"})
    bank(folder / "banks/full-eval-0.npz", "yamnet-ft", sets=["curated", "mixed", "everyday"], shard="0/2")  # not compared here
    (folder / "timing/yamnet-cpu2.json").write_text("{}")


def run_ast(tmp_path, monkeypatch, fail=(), sources=(), key="secret-key", finetune=finetune_output, **attached):
    """Run em11-ast-finetune.ipynb cell by cell with stand-ins; ``attached`` are name=function(folder) that fill
    more attached outputs. Returns the notebook's names, the stand-ins and the Kaggle working folder."""
    places = {p: tmp_path / Path(p).name for p in ("/kaggle/working", "/kaggle/input", "/tmp/encoremoment", "/tmp/em11-data", "/tmp/ast",
                                                   "/tmp/em11-extra", "/tmp/em11-added", "/tmp/preflight")}
    for p in places.values():
        p.mkdir()
    places["/tmp/em11-uploaders.json"] = tmp_path / "em11-uploaders.json"
    places["/tmp/em11-fsd50k"] = tmp_path / "em11-fsd50k"
    manifest = {"limit": None, "files": {"x": 1}, "created": CREATED, "checks": {"copy_used": True}, "selection": {}}
    prepared = tmp_path / "input/notebooks/me/prepare"
    prepared.mkdir(parents=True)
    with tarfile.open(prepared / "em11-data.tar", "w") as t:
        for name, text in (("manifest.json", json.dumps(manifest)), ("verify-report.md", "ok\n"),
                           ("code.json", json.dumps({"repo": "https://example.invalid/repo.git", "commit": "c"}))):
            info = tarfile.TarInfo(f"em11-data/{name}")
            info.size = len(text.encode())
            t.addfile(info, io.BytesIO(text.encode()))
    if finetune:
        finetune(tmp_path / "input/notebooks/me/finetune")
    for name, fill in attached.items():
        fill(tmp_path / "input/notebooks/me" / name)

    stand = AstStand(monkeypatch, fail, sources)
    for var in ("TF_CPP_MIN_LOG_LEVEL", "FREESOUND_KEY"):
        monkeypatch.setenv(var, "")
    client = types.SimpleNamespace(get_secret=lambda name: key) if key is not None else None
    monkeypatch.setitem(sys.modules, "kaggle_secrets", types.SimpleNamespace(UserSecretsClient=lambda: client) if client else None)
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(Markdown=str, display=lambda *a: None))
    ns = {"__name__": "__main__"}
    for i, code in enumerate(code_cells("em11-ast-finetune.ipynb")):
        for a, b in places.items():
            code = code.replace(a, str(b))
        exec(compile(code, f"cell {i}", "exec"), ns)
        if "def on_gpus" in code:
            ns.update(sh=stand.sh, out=stand.out, venv=lambda name, requirements: f"/venv-{name}/bin/python",
                      subprocess=types.SimpleNamespace(Popen=stand.popen, STDOUT=-2, CalledProcessError=subprocess.CalledProcessError),
                      time=types.SimpleNamespace(time=time.time, sleep=lambda s: None))
    return ns, stand, places["/kaggle/working"]


HEAD = ["head-eval-0", "head-eval-1", *(f"head-dev-{k}" for k in range(5))]


def test_ast_notebook_preflights_then_trains_scores_and_compares(tmp_path, monkeypatch, capsys):
    ns, stand, work = run_ast(tmp_path, monkeypatch)

    log = capsys.readouterr().out
    assert "secret-key" not in log and ns["KEY"]
    assert log.index("PREFLIGHT PASSED") < log.index("started train\n")
    preflight, main = split_run(stand)
    assert ("extra", 16) in preflight and ("added", 2, "em11-added-tmp", True) in preflight and ("folds", 2, True) in preflight
    assert [r[0] for r in stand.ran[:3]] == ["fsd50k", "uploaders", "folds"] and stand.ran.count(("fsd50k",)) == 1
    assert [r for r in preflight if r[0] == "train"] == [("train", "ast-lora", 0, 2, 1, True, True), ("train", "ast-lora-fold-1", 1, 2, 1, True, True)]
    assert {r[1]: r[2:] for r in preflight if r[0] == "score"} == {
        "cut1s-0.npz": ("ast-cut1s", "curated,mixed,dev,everyday", "0/1", "selection.json"),
        "ast-lora-eval-0.npz": ("ast-lora", "curated,mixed,everyday", "0/1", "selection.json"),
        "ast-lora-dev.npz": ("ast-lora", "dev", "0/1", "fold-0.json"),
        "ast-lora-dev-1.npz": ("ast-lora", "dev", "0/1", "fold-1.json")}
    assert preflight[-1] == ("analyze", {"yamnet": ["yamnet"], "yamnet-head": HEAD, "ast-cut1s": ["cut1s-0"],
                                         "ast-lora": ["ast-lora-eval-0", "ast-lora-dev", "ast-lora-dev-1"]}, True, {})

    assert ("extra", None) in main and ("added", None, "em11-added-tmp", False) in main
    assert sorted(r for r in main if r[0] == "train") == sorted(
        [("train", "ast-lora", 0, 5, 4, True, True)] + [("train", f"ast-lora-fold-{k}", k, 5, 4, True, True) for k in range(1, 5)])
    assert {r[1]: r[2:] for r in main if r[0] == "score"} == {
        **{f"cut1s-{g}.npz": ("ast-cut1s", "curated,mixed,dev,everyday", f"{g}/2", None) for g in range(2)},
        **{f"ast-lora-eval-{g}.npz": ("ast-lora", "curated,mixed,everyday", f"{g}/2", None) for g in range(2)},
        "ast-lora-dev.npz": ("ast-lora", "dev", "0/1", "fold-0.json"),
        **{f"ast-lora-dev-{k}.npz": ("ast-lora", "dev", "0/1", f"fold-{k}.json") for k in range(1, 5)}}
    assert [r[1] for r in main if r[0] == "timing"] == ["cut1s-t4.json", "cut1s-cpu2.json"]
    assert main[-1] == ("analyze", {"yamnet": ["yamnet"], "yamnet-head": HEAD, "ast-cut1s": ["cut1s-0", "cut1s-1"],
                                    "ast-lora": ["ast-lora-eval-0", "ast-lora-eval-1", "ast-lora-dev",
                                                 *(f"ast-lora-dev-{k}" for k in range(1, 5))]}, False, {})
    assert stand.clean_only == [True, False]  # the preflight's few clips get other playback than in notebook 3's files
    assert json.loads((work / "results/training.json").read_text())["fold"] == 0
    folds = json.loads((work / "results/training-folds.json").read_text())
    assert {k: v["fold"] for k, v in folds.items()} == {str(k): k for k in range(5)}
    run = json.loads((work / "results/run.json").read_text())
    assert run["complete"] is True and run["notes"] == [] and "RUN COMPLETE" in log
    assert "Note" not in (work / "results/report.md").read_text()
    assert not any("secret-key" in f.read_text(errors="replace") for f in work.rglob("*") if f.is_file())


@pytest.mark.parametrize("key", [None, "", "  "])
def test_ast_notebook_without_a_freesound_key_trains_without_the_gasps_and_says_so(tmp_path, monkeypatch, capsys, key):
    ns, stand, work = run_ast(tmp_path, monkeypatch, key=key)
    log = capsys.readouterr().out
    assert log.index("No FREESOUND_KEY secret") < log.index("PREFLIGHT PASSED") and not ns["FAILED"]
    assert "Training without: freesound" in log
    note = "this model was trained WITHOUT Freesound gasps (no FREESOUND_KEY secret)"
    assert json.loads((work / "results/run.json").read_text())["notes"] == [note]
    assert note in (work / "results/report.md").read_text() and "RUN COMPLETE" in log


@pytest.mark.parametrize("fail, sources, failed, trained", [
    # the extra clips cannot be fetched, or every added clip: training goes on without them
    (["em11-extra"], (), {"extra": "CalledProcessError"}, (False, True)),
    (["em11-added"], (), {"added": "CalledProcessError"}, (True, False)),
    # two sources fail inside added: the third is used
    ([], ("vocalsound", "freesound"), {"added vocalsound": "RuntimeError", "added freesound": "RuntimeError"}, (True, True)),
    # AST as published cannot be scored on one GPU, nor timed: the others are compared
    (["cut1s-1", "cut1s-t4"], (), {"cut1s-1": "exit 1", "timing cut1s-t4.json": "CalledProcessError", "analyze ast-cut1s": "left out: needs"}, (True, True)),
])
def test_an_ast_stage_that_fails_after_the_preflight_still_lets_the_notebook_finish(
        tmp_path, monkeypatch, capsys, fail, sources, failed, trained):
    ns, stand, work = run_ast(tmp_path, monkeypatch, fail=fail, sources=sources)  # no exception: Kaggle keeps the output

    assert set(ns["FAILED"]) == set(failed)
    assert all(ns["FAILED"][name].startswith(why) for name, why in failed.items())
    _, main = split_run(stand)
    assert [r[5:] for r in main if r[0] == "train"] == [trained] * 5
    assert main[-1][0] == "analyze" and ("ast-cut1s" in main[-1][1]) is ("cut1s-1" not in fail)
    run = json.loads((work / "results/run.json").read_text())
    assert run["complete"] is False and set(run["failed"]) == set(failed)
    assert run["notes"] == ([] if trained[1] and not sources else ["this model was trained WITHOUT Freesound gasps"])
    assert "RUN INCOMPLETE" in capsys.readouterr().out


def test_ast_notebook_without_a_trained_model_keeps_its_other_scores(tmp_path, monkeypatch, capsys):
    real = AstStand._ast_train

    def only_preflight(self, a):  # the long training crashes
        if not a.selection:
            raise SystemExit("out of memory")
        real(self, a)

    monkeypatch.setattr(AstStand, "_ast_train", only_preflight)
    monkeypatch.setattr(AstStand, "ast_tool", lambda self, argv, f=AstStand.ast_tool: _survives(f, self, argv))
    ns, stand, work = run_ast(tmp_path, monkeypatch)
    assert {"train", "ast-lora-eval-0", "ast-lora-eval-1", "ast-lora-dev", "analyze ast-lora", "analyze",
            *(f"train-fold-{k}" for k in range(1, 5)), *(f"ast-lora-dev-{k}" for k in range(1, 5))} == set(ns["FAILED"])
    assert ns["FAILED"]["ast-lora-dev"] == "not run: needs ast-lora.safetensors"
    assert (work / "banks/cut1s-0.npz").exists() and not (work / "results/training.json").exists()
    assert "RUN INCOMPLETE" in capsys.readouterr().out


def test_an_ast_fold_whose_training_fails_is_left_out_of_the_levels_and_the_report_says_so(tmp_path, monkeypatch, capsys):
    ns, stand, work = run_ast(tmp_path, monkeypatch, fail=["ast-lora-fold-3"])
    assert set(ns["FAILED"]) == {"train-fold-3", "ast-lora-dev-3"} and ns["FAILED"]["ast-lora-dev-3"] == "not run: needs ast-lora-fold-3.safetensors"
    _, main = split_run(stand)
    assert main[-1][1]["ast-lora"] == ["ast-lora-eval-0", "ast-lora-eval-1", "ast-lora-dev", "ast-lora-dev-1", "ast-lora-dev-2", "ast-lora-dev-4"]
    note = "ast-lora's levels come from 4 of 5 folds' dev clips"
    run = json.loads((work / "results/run.json").read_text())
    assert run["complete"] is False and any(note in n for n in run["notes"]) and note in (work / "results/report.md").read_text()
    assert "RUN INCOMPLETE" in capsys.readouterr().out


def test_the_model_to_keep_is_the_only_one_that_scores_the_eval_clips(tmp_path, monkeypatch):
    _, stand, work = run_ast(tmp_path, monkeypatch)
    _, main = split_run(stand)
    scored = {r[1] for r in main if r[0] == "score" and r[3] != "dev" and r[2] == "ast-lora"}
    assert scored == {"ast-lora-eval-0.npz", "ast-lora-eval-1.npz"}
    keep, others = sha(work / "models/ast-lora.safetensors"), {sha(work / f"models/ast-lora-fold-{k}.safetensors") for k in range(1, 5)}
    assert len(others) == 4 and keep not in others
    for f in (work / "banks").glob("ast-lora-*.npz"):
        with np.load(f) as z:
            digest = json.loads(str(z["meta"]))["scorer"]["adapter_sha256"]
        fold = f.stem.rpartition("-")[2]
        assert digest == (sha(work / f"models/ast-lora-fold-{fold}.safetensors") if f.stem.startswith("ast-lora-dev-") else keep), f.name


def _survives(f, self, argv):
    try:
        return f(self, argv)
    except SystemExit:
        return False


def test_ast_notebook_stops_when_notebook_3s_scores_are_not_attached(tmp_path, monkeypatch):
    def half(folder):
        finetune_output(folder)
        (folder / "banks/head-eval-1.npz").unlink()
        (folder / "banks/head-dev-3.npz").unlink()
        bank(folder / "banks/yamnet.npz", "yamnet", sets=list(core.SETS), created="another prepare run")

    with pytest.raises(SystemExit, match=r"notebook 3's final output.*yamnet.npz, every share of head-eval.*head-dev-0..4"):
        run_ast(tmp_path, monkeypatch, finetune=half)


def test_ast_notebook_compares_with_notebook_3s_final_run_when_its_first_run_is_attached_too(tmp_path, monkeypatch):
    """On 2026-11-30 both were attached and the first run's yamnet-head was compared. Whatever the
    order of the folders, only the final run's scores are used."""
    ns, stand, work = run_ast(tmp_path, monkeypatch, **{name: lambda folder: finetune_output(folder, final=False)
                                                        for name in ("a_first_run", "m_first_run", "z_first_run")})
    for f in (work / "banks").glob("head-eval-*.npz"):
        with np.load(f) as z:
            assert json.loads(str(z["meta"]))["scorer"]["model"] == "yamnet-ft:head-final", f.name
    assert ns["FAILED"] == {}


def test_ast_notebook_does_not_compare_with_notebook_3s_first_run_alone(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="every share of head-eval"):
        run_ast(tmp_path, monkeypatch, finetune=lambda folder: finetune_output(folder, final=False))


def test_an_ast_preflight_failure_stops_the_notebook_before_any_long_stage(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="preflight-ast-lora-dev failed"):
        run_ast(tmp_path, monkeypatch, fail=["ast-lora-dev"])


def earlier_ast(folder, added=ALL_ADDED, created=CREATED, others=(), **meta):
    """The output of an earlier run of notebook 4: copies of notebook 3's files, the model and its scores, and the
    models of the folds ``others`` with their dev scores."""
    finetune_output(folder)
    (folder / "models").mkdir()
    lora(folder / "models/ast-lora.safetensors", created=created, added=added, **meta)
    for k in others:
        path = folder / f"models/ast-lora-fold-{k}.safetensors"
        lora(path, created=created, added=added, fold=k)
        bank(folder / f"banks/ast-lora-dev-{k}.npz", "ast-lora", shard="0/1", scorer={"adapter_sha256": sha(path)}, selection=f"/kaggle/working/folds/fold-{k}.json")
    digest = {"adapter_sha256": sha(folder / "models/ast-lora.safetensors")}
    bank(folder / "banks/ast-lora-eval-0.npz", "ast-lora", sets=["curated", "mixed", "everyday"], shard="0/2", scorer=digest)
    bank(folder / "banks/ast-lora-eval-1.npz", "ast-lora", shard="1/2", scorer={"adapter_sha256": "another model"})
    bank(folder / "banks/ast-lora-dev.npz", "ast-lora", shard="0/1", scorer=digest, selection="/kaggle/working/folds/fold-0.json")


def compare_output(folder):
    """Notebook 2's output: AST as published, complete, with its timings."""
    for d in ("banks", "timing"):
        (folder / d).mkdir(parents=True)
    for g in range(2):
        bank(folder / f"banks/cut1s-{g}.npz", "ast-cut1s", sets=list(core.SETS), shard=f"{g}/2")
    (folder / "timing/cut1s-t4.json").write_text("{}")
    (folder / "timing/cut1s-cpu2.json").write_text("{}")


def test_ast_notebook_reuses_notebook_2s_scores_and_an_earlier_runs_models(tmp_path, monkeypatch, capsys):
    ns, stand, work = run_ast(tmp_path, monkeypatch, compare=compare_output, earlier=lambda folder: earlier_ast(folder, others=range(1, 5)))
    assert {"cut1s-0.npz", "cut1s-1.npz", "cut1s-t4.json", "cut1s-cpu2.json", "ast-lora.safetensors", "ast-lora-eval-0.npz",
            "ast-lora-dev.npz", "yamnet.npz"} <= set(ns["REUSED"])
    _, main = split_run(stand)
    assert [r[1] for r in main if r[0] == "score"] == ["ast-lora-eval-1.npz"]  # the one scored with another model
    assert not any(r[0] in ("train", "extra", "added", "timing") for r in main)
    run = json.loads((work / "results/run.json").read_text())
    assert run["complete"] is True and run["notes"] == []
    assert "every model is kept from an earlier run" in capsys.readouterr().out
    assert {f"ast-lora-fold-{k}.safetensors" for k in range(1, 5)} | {f"ast-lora-dev-{k}.npz" for k in range(1, 5)} <= set(ns["REUSED"])


def test_ast_notebook_trains_only_the_folds_an_earlier_run_lacks(tmp_path, monkeypatch, capsys):
    """The first run of notebook 4 had one model: attached, it is kept with its scores, and the others are trained."""
    ns, stand, work = run_ast(tmp_path, monkeypatch, compare=compare_output, earlier=earlier_ast)
    _, main = split_run(stand)
    assert sorted(r[1:4] for r in main if r[0] == "train") == [(f"ast-lora-fold-{k}", k, 5) for k in range(1, 5)]
    assert sorted(r[1] for r in main if r[0] == "score") == ["ast-lora-dev-1.npz", "ast-lora-dev-2.npz", "ast-lora-dev-3.npz", "ast-lora-dev-4.npz", "ast-lora-eval-1.npz"]
    assert ("extra", None) in main and any(r[0] == "added" for r in main)  # the new models are trained with the same clips
    assert main[-1][1]["ast-lora"] == ["ast-lora-eval-0", "ast-lora-eval-1", "ast-lora-dev", *(f"ast-lora-dev-{k}" for k in range(1, 5))]
    assert "RUN COMPLETE" in capsys.readouterr().out


@pytest.mark.parametrize("key, meta, reused", [
    ("secret-key", {"added": {"sources": {}, "failed": {"freesound": "no key"}}}, False),  # the key is here now: train with the gasps
    (None, {"added": {"sources": {}, "failed": {"freesound": "no key"}}}, True),
    (None, {"added": {"sources": {}, "failed": {"vocalsound": "link"}}}, False),
    ("secret-key", {"added": None}, False),
    ("secret-key", {"extra": None}, False),
    ("secret-key", {"epochs": 1}, False),
    ("secret-key", {"fold": 1}, False),
    ("secret-key", {"folds_sha256": "other folds"}, False),
    ("secret-key", {"created": "another prepare run"}, False),
    ("secret-key", {"selection": "/tmp/preflight/selection.json"}, False),
])
def test_ast_notebook_reuses_only_a_model_trained_the_same_way(tmp_path, monkeypatch, key, meta, reused):
    ns, stand, work = run_ast(tmp_path, monkeypatch, key=key, earlier=lambda folder: earlier_ast(folder, **meta))
    _, main = split_run(stand)
    assert ("ast-lora.safetensors" in ns["REUSED"]) is reused
    assert any(r[:2] == ("train", "ast-lora") for r in main) is not reused
    assert any(r[1] == "ast-lora-dev.npz" for r in main if r[0] == "score") is not reused


# ---- notebooks 5 and 6: the face models ---------------------------------------------------------------

class FaceStand:
    """Stand-ins for the commands of the face notebooks: each goes through its tool's real parser, must find the files
    it reads, and writes what it would write. A command whose output's name is in ``fail`` fails after the preflight."""

    def __init__(self, fail=(), lost=(), digest="d1"):
        self.ran, self.fail, self.lost, self.digest, self.python = [], set(fail), list(lost), digest, {}

    def sh(self, *cmd, check=True, cwd=None, tail=None):
        cmd = [str(c) for c in cmd]
        tool = Path(cmd[1]).stem if len(cmd) > 1 else ""
        module = {"face_data": face_data, "face_eval": face_eval, "face_head": face_head, "face_convnext": face_convnext}.get(tool)
        if module is None:
            self.ran.append((False, " ".join(cmd[:3])))
            return 0
        a = module.parser().parse_args(cmd[2:])
        preflight = "preflight" in " ".join(cmd)
        if not preflight and a.cmd not in ("model", "check") and a.out.name in self.fail:
            raise subprocess.CalledProcessError(1, cmd)
        for name in ("data", "model", "detector", "onnx", "weights", "fer", "celeba"):
            if isinstance(f := getattr(a, name, None), Path):
                assert f.exists(), f"{tool} {a.cmd} reads {f}, which nothing wrote"
        if tool in ("face_head", "face_convnext"):
            assert (a.data / "manifest.json").exists() and (a.faces / "index.json").exists()
        getattr(self, f"{tool}_{a.cmd}")(a)
        self.ran.append((preflight, tool, a.cmd, Path(getattr(a, "out", "")).name, Path(cmd[0]).parts[-3]))
        return 0

    @staticmethod
    def out(*cmd, cwd=None):
        text = " ".join(map(str, cmd))
        return "f" * 40 if "rev-parse" in text else "2" if "device_count" in text else ""

    def face_data_model(self, a):
        a.out.write_text(a.name)

    def face_data_check(self, a):
        pass

    def face_data_prepare(self, a):
        a.out.mkdir(parents=True)
        a.tmp.mkdir(exist_ok=True)
        failed = {} if a.limit else {n: "RuntimeError: gone" for n in self.lost}
        assert bool(a.limit) == a.keep_downloads
        (a.out / "manifest.json").write_text(json.dumps({"digest": self.digest, "items": [1], "failed": failed, "counts": {}}))

    def face_data_faces(self, a):
        assert a.model.read_text() == {"yunet": "yunet", "mediapipe": "landmarker"}[a.detector]
        a.out.mkdir(parents=True)
        (a.out / "index.json").write_text(json.dumps({"detector": a.detector, "splits": a.splits}))

    def face_convnext_train(self, a):
        assert a.weights.read_text() == "convnext" and self.index(a, "yunet") == "train,val,test" and a.device == "cuda:0"
        self.python["train"] = a.epochs, a.samples
        a.out.write_text("model")

    def face_head_train(self, a):
        assert self.index(a, "mediapipe") == "train,val,test"
        self.python["train"] = a.epochs, a.samples
        a.out.write_text("head")

    @staticmethod
    def index(a, detector):
        index = json.loads((a.faces / "index.json").read_text())
        assert index["detector"] == detector
        return index["splits"]

    def items(self, a, name):
        a.out.write_text(json.dumps({"name": name, "digest": self.digest}))

    def face_convnext_score(self, a):
        assert self.index(a, "yunet")
        self.items(a, a.name)

    def face_head_score(self, a):
        assert self.index(a, "mediapipe")
        self.items(a, a.name)

    def face_head_today(self, a):
        assert "val,test" in self.index(a, "mediapipe")
        self.items(a, face_eval.TODAY)

    def face_convnext_export(self, a):
        a.out.write_text("onnx")

    def face_convnext_timing(self, a):
        a.out.write_text("{}")

    def face_eval_analyze(self, a):
        self.python["analyze"] = [json.loads(f.read_text())["name"] for f in a.items], [f.name for f in a.timing]
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "report.md").write_text("# report\n")


def run_face(name, tmp_path, monkeypatch, attached=(), **options):
    """Run a face notebook cell by cell with stand-ins; ``attached`` are (items name, digest) in another notebook's output."""
    places = {p: tmp_path / Path(p).name for p in ("/kaggle/working", "/kaggle/input", "/tmp/encoremoment")}
    for p in places.values():
        p.mkdir()
    for p in ("/tmp/face-data", "/tmp/face-tmp", "/tmp/preflight", "/tmp/yunet.onnx", "/tmp/face_landmarker.task", "/tmp/convnext.safetensors",
              "/tmp/faces-yunet", "/tmp/faces-mediapipe"):
        places[p] = tmp_path / Path(p).name
    datasets = {"deadskull7/fer2013": tmp_path / "input/fer2013", "jessicali9530/celeba-dataset": tmp_path / "input/celeba-dataset"}
    for folder in datasets.values():
        folder.mkdir()
    (datasets["deadskull7/fer2013"] / "fer2013.csv").write_text("x")
    for n, (model_name, digest) in enumerate(attached):
        folder = tmp_path / f"input/notebooks/me/other{n}/results"
        folder.mkdir(parents=True)
        (folder / f"items-{model_name}.json").write_text(json.dumps({"name": model_name, "digest": digest}))
        (folder / "items-broken.json").write_text("[1")
        (folder / "items-list.json").write_text("[1]")
    stand = FaceStand(**options)
    monkeypatch.setenv("TF_CPP_MIN_LOG_LEVEL", "")
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(Markdown=str, display=lambda *a: None))
    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(dataset_download=lambda handle: str(datasets[handle])))
    ns = {"__name__": "__main__"}
    for i, code in enumerate(code_cells(name)):
        for a, b in places.items():
            code = code.replace(a, str(b))
        exec(compile(code, f"cell {i}", "exec"), ns)
        if "def stage" in code:
            ns.update(sh=stand.sh, out=stand.out, venv=lambda name, requirements: Path(f"/venv-{name}/bin/python"))
            assert (KAGGLE / "requirements-face-convnext.txt").exists()
    return ns, stand, places["/kaggle/working"]


def run_json(work):
    return json.loads((work / "results/run.json").read_text())


CONVNEXT = [("face_data", "prepare", "face-data", "venv-convnext"), ("face_data", "faces", "faces-yunet", "venv-convnext"),
            ("face_data", "faces", "faces-mediapipe", "venv-mediapipe"), ("face_convnext", "train", "convnext.safetensors", "venv-convnext"),
            ("face_convnext", "score", "items-convnext.json", "venv-convnext"), ("face_convnext", "export", "convnext.onnx", "venv-convnext"),
            ("face_convnext", "timing", "timing.json", "venv-convnext"), ("face_head", "today", "items-today.json", "venv-mediapipe"),
            ("face_eval", "analyze", "results", "venv-convnext")]
HEAD_RUN = [("face_data", "prepare", "face-data"), ("face_data", "faces", "faces-mediapipe"), ("face_head", "train", "mediapipe-head.json"),
            ("face_head", "score", "items-mediapipe-head.json"), ("face_head", "today", "items-today.json"), ("face_eval", "analyze", "results")]


def test_convnext_notebook_preflights_then_runs_every_stage(tmp_path, monkeypatch, capsys):
    ns, stand, work = run_face("em-face-convnext.ipynb", tmp_path, monkeypatch)
    log = capsys.readouterr().out
    assert "PREFLIGHT PASSED" in log and "RUN COMPLETE" in log
    tools = [r for r in stand.ran if len(r) > 2]
    assert [r[1:] for r in tools if not r[0]][-9:] == CONVNEXT
    assert [r[1:3] for r in tools if r[0]] == [r[:2] for r in CONVNEXT]  # every stage, small
    assert stand.python["train"] == (8, 60000) and stand.python["analyze"] == (["convnext", "today"], ["timing.json"])
    run = run_json(work)
    assert run["complete"] is True and run["digest"] == "d1" and run["failed"] == {}
    assert sorted(f.name for f in (work / "models").iterdir()) == ["convnext.onnx", "convnext.safetensors"]
    assert ns["DATASETS"] == face_data.KAGGLE


def test_mediapipe_notebook_preflights_then_runs_every_stage(tmp_path, monkeypatch, capsys):
    ns, stand, work = run_face("em-face-mediapipe.ipynb", tmp_path, monkeypatch)
    log = capsys.readouterr().out
    assert "PREFLIGHT PASSED" in log and "RUN COMPLETE" in log and "nvidia" not in log
    tools = [r for r in stand.ran if len(r) > 2]
    assert [r[1:4] for r in tools if not r[0]][-6:] == HEAD_RUN and [r[1:3] for r in tools if r[0]] == [r[:2] for r in HEAD_RUN]
    assert {r[4] for r in tools} == {"venv-mediapipe"}  # no GPU library
    assert stand.python["train"] == (60, 60000) and stand.python["analyze"] == (["mediapipe-head", "today"], [])
    assert [f.name for f in (work / "models").iterdir()] == ["mediapipe-head.json"] and ns["DATASETS"] == face_data.KAGGLE


@pytest.mark.parametrize("name,fail,failed", [
    ("em-face-convnext.ipynb", "face-data", {"data", "faces yunet", "faces mediapipe", "train", "score", "export", "timing", "today", "analyze"}),
    ("em-face-convnext.ipynb", "faces-yunet", {"faces yunet", "train", "score", "export", "timing", "analyze"}),
    ("em-face-convnext.ipynb", "faces-mediapipe", {"faces mediapipe", "today"}),
    ("em-face-convnext.ipynb", "convnext.safetensors", {"train", "score", "export", "timing", "analyze"}),
    ("em-face-convnext.ipynb", "convnext.onnx", {"export", "timing"}),
    ("em-face-convnext.ipynb", "results", {"analyze"}),
    ("em-face-mediapipe.ipynb", "face-data", {"data", "faces mediapipe", "train", "score", "today", "analyze"}),
    ("em-face-mediapipe.ipynb", "faces-mediapipe", {"faces mediapipe", "train", "score", "today", "analyze"}),
    ("em-face-mediapipe.ipynb", "mediapipe-head.json", {"train", "score", "analyze"}),
    ("em-face-mediapipe.ipynb", "items-today.json", {"today"})])
def test_a_face_stage_that_fails_after_the_preflight_is_recorded_and_the_notebook_finishes(tmp_path, monkeypatch, capsys, name, fail, failed):
    _, stand, work = run_face(name, tmp_path, monkeypatch, fail={fail})
    run = run_json(work)
    assert set(run["failed"]) == failed and run["complete"] is False
    assert "RUN INCOMPLETE" in capsys.readouterr().out


def test_a_lost_archive_is_named_in_the_run_summary(tmp_path, monkeypatch):
    _, _, work = run_face("em-face-mediapipe.ipynb", tmp_path, monkeypatch, lost=["grid/s3.zip"])
    assert run_json(work)["failed"] == {"data grid/s3.zip": "RuntimeError: gone"}


def test_the_other_face_notebooks_scores_join_only_on_the_same_data(tmp_path, monkeypatch):
    _, stand, _ = run_face("em-face-convnext.ipynb", tmp_path, monkeypatch, attached=[("mediapipe-head", "d1"), ("today", "d1"), ("old", "d0")])
    assert stand.python["analyze"][0] == ["convnext", "today", "mediapipe-head"]


@pytest.mark.parametrize("name", ["em-face-convnext.ipynb", "em-face-mediapipe.ipynb"])
def test_a_face_preflight_that_fails_stops_the_notebook(tmp_path, monkeypatch, name):
    real = FaceStand.face_data_prepare

    def prepare(self, a):
        if a.limit:
            raise subprocess.CalledProcessError(1, ["prepare"])
        real(self, a)

    monkeypatch.setattr(FaceStand, "face_data_prepare", prepare)
    with pytest.raises(subprocess.CalledProcessError):
        run_face(name, tmp_path, monkeypatch)
