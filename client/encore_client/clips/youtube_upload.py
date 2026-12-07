"""YouTube desktop OAuth and resumable uploads. The UI communicates over private pipes."""
from __future__ import annotations

import http.client
import json
import mimetypes
import os
import re
import sys
import time
from pathlib import Path
from .youtube_config import desktop_registration

SCOPE = "https://www.googleapis.com/auth/youtube.upload"
PRIVACY = ("private", "unlisted", "public")


class UploadError(Exception):
    """A concise message suitable for the upload dialog."""


def video_metadata(title, description, privacy):
    title = title.strip()
    if not title or len(title) > 100 or any(ch in title for ch in "<>"):
        raise UploadError("Enter a title of 1–100 characters without angle brackets.")
    if len(description.encode("utf-8")) > 5000 or any(ch in description for ch in "<>"):
        raise UploadError("Use up to 5,000 UTF-8 bytes for the description and omit angle brackets.")
    if privacy not in PRIVACY:
        raise UploadError("Choose a privacy setting.")
    return {"snippet": {"title": title, "description": description, "categoryId": "22"},
            "status": {"privacyStatus": privacy}}


def trim_arguments(source, trim_ms, output):
    if (len(trim_ms) != 2 or any(type(value) is not int for value in trim_ms)
            or not 0 <= trim_ms[0] < trim_ms[1]):
        raise UploadError("The saved playback range is invalid. Check the clip before uploading.")
    start, end = trim_ms
    # Decode at the seek boundary. Stream-copy can include frames from an earlier keyframe.
    return ["-nostdin", "-hide_banner", "-loglevel", "error", "-abort_on", "empty_output", "-y",
            "-ss", f"{start / 1000:.3f}", "-i", str(source), "-t", f"{(end - start) / 1000:.3f}",
            "-map", "0:v:0", "-map", "0:a:0?", "-map_metadata", "-1", "-map_chapters", "-1",
            "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "6",
            "-crf", "32", "-b:v", "0", "-c:a", "libopus", str(output)]


def _keyring():
    """Use the native OS credential store when available, otherwise keep this login in memory."""
    if sys.platform == "darwin":
        from keyring.backends.macOS import Keyring
    elif sys.platform == "win32":
        from keyring.backends.Windows import WinVaultKeyring as Keyring
    else:
        from keyring.backends.SecretService import Keyring
    return Keyring()


def authorize(config_path, choose_account=False):
    if not config_path or not Path(config_path).is_file():
        raise UploadError("This copy has no YouTube app configuration. Import the team's Desktop app JSON.")
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from google.auth.exceptions import RefreshError
    from oauthlib.oauth2 import AccessDeniedError

    try:
        config = desktop_registration(json.loads(Path(config_path).read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, KeyError) as exc:
        raise UploadError("Import a valid Google Desktop app JSON for Encore Moment.") from exc
    info = config["installed"]
    service, account = "Encore Moment YouTube", info["client_id"]
    try:
        vault = _keyring()
        refresh = None if choose_account else vault.get_password(service, account)
    except Exception:
        vault, refresh = None, None  # Includes a locked/missing OS credential store.
    if refresh:
        credentials = Credentials(None, refresh_token=refresh, scopes=[SCOPE],
                                  token_uri=info["token_uri"], client_id=account,
                                  client_secret=info["client_secret"])
        try:
            credentials.refresh(Request())
        except RefreshError as exc:
            if not any(isinstance(detail, dict) and detail.get("error") == "invalid_grant"
                       for detail in exc.args):
                raise
        else:
            return json.loads(credentials.to_json())
    flow = InstalledAppFlow.from_client_config(config, scopes=[SCOPE], autogenerate_code_verifier=True)
    try:
        credentials = flow.run_local_server(
            host="127.0.0.1", port=0, prompt="select_account consent", timeout_seconds=180,
            authorization_prompt_message=None,
            success_message="Return to Encore Moment to finish your upload.")
    except AccessDeniedError:
        raise UploadError("Google account access was declined. Choose an account to try again.") from None
    if vault and credentials.refresh_token:
        try:
            vault.set_password(service, account, credentials.refresh_token)
        except Exception:
            pass  # The current process can still use the authorized credentials.
    return json.loads(credentials.to_json())


def send_video(credentials_info, path, metadata, progress):
    from google.oauth2.credentials import Credentials
    from google_auth_httplib2 import AuthorizedHttp
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseUpload, build_http

    credentials = Credentials.from_authorized_user_info(
        {"refresh_token": None, **credentials_info}, scopes=[SCOPE])
    # Google's transport preserves 308 as an upload acknowledgement.
    transport = AuthorizedHttp(credentials, http=build_http())
    with build("youtube", "v3", http=transport, static_discovery=True) as youtube, path.open("rb") as media:
        size = os.fstat(media.fileno()).st_size
        if not size:
            raise UploadError("The clip file is empty.")
        upload = MediaIoBaseUpload(media, mimetype=mimetypes.guess_type(path.name)[0] or
                                   "application/octet-stream", chunksize=1024 * 1024, resumable=True)
        request = youtube.videos().insert(part="snippet,status", body=metadata, media_body=upload)
        return transfer_chunks(lambda: google_chunk(request), progress)


def google_chunk(request):
    import httplib2
    from googleapiclient.errors import HttpError

    try:
        return request.next_chunk(num_retries=0)
    except HttpError as exc:
        if exc.resp.status in (429, 500, 502, 503, 504):
            raise ConnectionError("YouTube is temporarily unavailable.") from None
        # HttpError.__str__ includes the private resumable session URL.
        raise UploadError(f"YouTube ({exc.resp.status}): {exc.reason}") from None
    except httplib2.ServerNotFoundError as exc:
        raise ConnectionError("YouTube is unreachable.") from exc


def transfer_chunks(next_chunk, progress):
    # Calling the same request again checks the acknowledged byte offset after an
    # interruption, including when the response to the final chunk was lost.
    while True:
        for attempt in range(6):
            try:
                status, result = next_chunk()
                break
            except (OSError, http.client.HTTPException):
                if attempt == 5:
                    raise UploadError("Could not confirm the upload. Check YouTube Studio before retrying.") from None
                time.sleep(2 ** attempt)
        if result is not None:
            video_id = result.get("id", "")
            if not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
                raise UploadError("YouTube returned no video ID. Check YouTube Studio before retrying.")
            return video_id
        progress(min(99, int(status.progress() * 100)))


def emit(**message):
    print(json.dumps(message), flush=True)


def main():
    try:
        initial = json.loads(sys.stdin.readline())
        credentials = initial.get("credentials") or authorize(initial.get("config"), initial.get("choose_account"))
        emit(connected=credentials)
        # No media is sent until the user confirms in the dialog.
        line = sys.stdin.readline()
        if line:
            job = json.loads(line)
            metadata = video_metadata(job["title"], job["description"], job["privacy"])
            video_id = send_video(credentials, Path(job["path"]), metadata,
                                  lambda percent: emit(progress=percent))
            emit(video=video_id)
    except UploadError as exc:
        emit(error=str(exc))
        return 1
    except ImportError:
        emit(error="Install client/requirements.txt in the Python environment that runs Encore Moment.")
        return 1
    except Exception as exc:
        # OAuth and HTTP exceptions can contain tokens, callback URLs and session URIs.
        emit(error=f"YouTube connection failed ({type(exc).__name__}). "
                   "Reconnect your Google account and check the network.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
