"""Put together the model folder of a profile (encore_server/profiles.py), for ``--models``.

The published files are downloaded at pinned versions. The fine-tuned ones come from the notebooks' outputs: give the
folders that hold them with ``--from`` (searched with their subfolders). Every file with a known SHA-256 is checked.

    python server/tools/model_folder.py server models-server --from notebook4 --from notebook5
    python server/tools/model_folder.py device models-device --from notebook3 --from notebook6

Run it with the server's Python. Files already in the folder are kept when they are the right ones.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from encore_server.models import sha256_file, sha256_tree  # noqa: E402
from encore_server.profiles import PROFILES  # noqa: E402

AST = "https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/resolve/f826b80d28226b62986cc218e5cec390b1096902/"
PUBLIC = {
    "ast/config.json": AST + "config.json",
    "ast/preprocessor_config.json": AST + "preprocessor_config.json",
    "ast/model.safetensors": AST + "model.safetensors",
    "yunet.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/"
                  "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                            "face_landmarker.task",
}
TREES = ("yamnet-head",)  # a folder, packed as NAME.tar.gz by its notebook


def right(path: Path, digest: str | None) -> bool:
    if path.is_dir():
        try:
            return sha256_tree(path) == digest
        except FileNotFoundError:
            return False
    return path.is_file() and digest in (None, sha256_file(path))


def download(url: str, out: Path, digest: str | None) -> None:
    part = out.with_name(out.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as f:
        shutil.copyfileobj(response, f, 1 << 20)
    if not right(part, digest):
        part.unlink()
        raise SystemExit(f"{url}: not the expected file")
    part.replace(out)


def unpack(archive: Path, name: str, out: Path, digest: str) -> bool:
    """The folder ``name`` inside ``archive``, if it is the right one."""
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        found = Path(tmp) / name
        if not right(found, digest):
            return False
        shutil.rmtree(out, ignore_errors=True)
        shutil.move(found, out)
        return True


def collect(name: str, out: Path, digest: str, sources: list[Path]) -> None:
    """One fine-tuned file or folder from the notebooks' outputs."""
    seen = []
    for source in sources:
        if name in TREES:
            for archive in sorted(source.rglob(name + ".tar.gz")):
                seen.append(archive)
                if unpack(archive, name, out, digest):
                    return
        for path in sorted(source.rglob(name)):
            seen.append(path)
            if path.is_dir() == (name in TREES) and right(path, digest):
                if path.is_dir():
                    shutil.rmtree(out, ignore_errors=True)
                    shutil.copytree(path, out)
                else:
                    shutil.copyfile(path, out)
                return
    wrong = "".join(f"\n  {p}: another version" for p in seen)
    raise SystemExit(f"{name} (SHA-256 {digest}) is in none of the --from folders{wrong}")


def build(profile, out: Path, sources: list[Path]) -> None:
    for name, digest in profile.files.items():
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if right(path, digest):
            print(f"{name}: already there")
        elif name in PUBLIC:
            print(f"{name}: downloading {PUBLIC[name]}")
            download(PUBLIC[name], path, digest)
        else:
            collect(name, path, digest, sources)
            print(f"{name}: copied")
    profile.check(out)
    print(f"{out}: complete for --profile {profile.name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile", choices=tuple(PROFILES))
    ap.add_argument("out", type=Path, help="the folder to make")
    ap.add_argument("--from", dest="sources", type=Path, action="append", default=[], metavar="FOLDER",
                    help="a folder with notebook outputs (repeatable)")
    args = ap.parse_args(argv)
    for source in args.sources:
        if not source.is_dir():
            ap.error(f"--from {source}: no such folder")
    build(PROFILES[args.profile], args.out, args.sources)
    return 0


if __name__ == "__main__":
    sys.exit(main())
