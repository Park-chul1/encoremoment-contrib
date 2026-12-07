"""Build the desktop source distribution with the team's installed-app registration."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "client"))
from encore_client.clips.youtube_config import desktop_registration


def build_archive(repo, registration, destination):
    config = desktop_registration(registration)
    prefix = "encore-moment/"
    entry = prefix + "client/encore_client/youtube-desktop.json"
    # Build beside the destination so a failed build cannot replace a working archive.
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "release.zip"
        subprocess.run(["git", "archive", "--format=zip", "--prefix=" + prefix,
                        "--output=" + str(archive.resolve()), "HEAD"], cwd=repo, check=True)
        with ZipFile(archive, "a") as bundle:
            if entry in bundle.namelist():
                raise ValueError("Remove the tracked OAuth configuration before packaging.")
            bundle.writestr(entry, json.dumps(config))
        os.replace(archive, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-config", type=Path, help="Google Desktop app JSON from the team project")
    parser.add_argument("--output", type=Path, default=Path("encore-moment-youtube.zip"))
    args = parser.parse_args()
    raw = (args.client_config.read_text(encoding="utf-8-sig") if args.client_config
           else os.getenv("ENCORE_YOUTUBE_DESKTOP_JSON"))
    if not raw:
        parser.error("Provide --client-config or configure the ENCORE_YOUTUBE_DESKTOP_JSON release secret.")
    try:
        build_archive(ROOT, json.loads(raw), args.output)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
