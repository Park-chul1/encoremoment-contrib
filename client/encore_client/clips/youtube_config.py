"""Locate and import Encore Moment's Google Desktop app registration."""
import json
import os
import sys
import tempfile
from pathlib import Path

BUNDLED_CONFIG = Path(__file__).resolve().parents[1] / "youtube-desktop.json"


def user_config():
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA") or Path.home() / "AppData/Roaming")
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "EncoreMoment/youtube-desktop.json"


def find_config():
    override = os.environ.get("ENCORE_YOUTUBE_CLIENT_CONFIG")
    candidates = [Path(override).expanduser()] if override else []
    for path in [*candidates, user_config(), BUNDLED_CONFIG]:
        if path.is_file():
            return path.resolve()
    return None


def desktop_registration(raw):
    """Only desktop registration fields can enter a bundle, never account credentials."""
    installed = raw.get("installed") if isinstance(raw, dict) else None
    if not isinstance(installed, dict):
        raise ValueError("Select the JSON for a Google OAuth client of type Desktop app.")
    client_id, secret = installed.get("client_id"), installed.get("client_secret")
    if not (isinstance(client_id, str) and client_id.endswith(".apps.googleusercontent.com")
            and isinstance(secret, str) and secret.strip()):
        raise ValueError("The Desktop app JSON is missing its Google client ID or client secret.")
    return {"installed": {"client_id": client_id, "client_secret": secret,
                          "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                          "token_uri": "https://oauth2.googleapis.com/token",
                          "redirect_uris": ["http://localhost"]}}


def import_config(source):
    config = desktop_registration(json.loads(source.read_text(encoding="utf-8-sig")))
    target = user_config()
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(config, out)
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target
