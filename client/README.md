# PC client integration

See the [root README](../README.md) for the common entry point and team workflow, and [desktop runtime and model training](../docs/desktop-runtime.md) for the current data flow. The [earlier architecture notes](../docs/architecture.md) record the first desktop milestone.

- Normal launch: `python -m encore_client` (run from this folder)
- Built-in demo server and integrated UI: `python -m encore_client --demo`
- Windows UI development: `python -m encore_client --demo --no-player`
- Automated delivery check: `python -m encore_client --demo --headless`
- Integration tests: `python -m pytest -q` from the repository root

`ui_main.py` and `python -m encore_client.session` are aliases for the common entry point.
The documentation below preserves implementation details for the player and EM-23. Earlier test counts describe their original validation; consult the PR for the latest integration results.

## Share a saved clip to Instagram or Twitch

In **Saved clips**, select a playable clip, choose **Share… → Instagram** or **Share… → Twitch**, then choose where to save the MP4. The app exports the camera and recorded room audio between the current trim borders. It opens the platform in your browser once the export finishes. Use **Copy file path** in the dialog to locate the MP4 in the site's file picker.

| Destination | Export | Finish in the browser |
|---|---|---|
| Instagram | 720 × 1280 at 30 fps, padded to keep everyone in frame | Choose **Create → Post**, select the MP4, review the preview and share. |
| Twitch | Original camera aspect ratio and frame rate | Open **Content → Video Producer → Upload**, select the MP4 and review publication settings. File uploads require an Affiliate or Partner account. [Twitch upload guide](https://help.twitch.tv/s/article/video-on-demand?language=en_US) |

Both exports use FFmpeg and ffprobe with H.264 video and AAC for clips with audio. The saved MP4 stays on your computer if you close the browser or need to retry.

## Upload a saved clip to YouTube

Download and extract **encore-moment-youtube.zip** from a configured [team release](https://github.com/SWE-encore/encoremoment/releases), then install and launch the desktop app with the normal Quick Start. The archive includes the team's app registration. The standard Python install includes the Google upload client and an FFmpeg fallback on supported platforms.

1. In **Saved clips**, select a ready or playable partial clip and click **Upload to YouTube…**.
2. On first use, choose your channel in the Google browser window and grant the upload permission. The app remembers the connection in your OS credential store when available. On a device without an accessible store, the connection lasts for the app session. Use **Choose Google account** to switch.
3. Review the title, description and visibility, initially **Private**. Click **Upload**, then **Open on YouTube** when YouTube confirms receipt.

The upload uses the camera video and its recorded room audio. When the clip has editing borders, the app prepares just the chosen range in a temporary WebM. Clips without borders upload in full. The transfer resumes after brief interruptions while the dialog is open. If the final confirmation is lost, check YouTube Studio before retrying. To revoke access, remove Encore Moment from [Google Account connections](https://myaccount.google.com/connections).

### One-time setup for the release maintainer

1. In the team [Google Cloud project](https://console.cloud.google.com/apis/library/youtube.googleapis.com), enable **YouTube Data API v3**. Configure the Google Auth Platform consent screen for `https://www.googleapis.com/auth/youtube.upload`. In Testing, add the accounts that will try the app. Create a **Desktop app** OAuth client and download its JSON.
2. Set the repository Actions secret **ENCORE_YOUTUBE_DESKTOP_JSON** to the downloaded Desktop app JSON. From a terminal with GitHub CLI access to this repository:

   ```sh
   gh secret set ENCORE_YOUTUBE_DESKTOP_JSON --repo SWE-encore/encoremoment < /path/to/desktop-client.json
   ```

3. Publishing a GitHub release attaches the configured ZIP automatically. Run **Package YouTube-enabled desktop client** manually to create a test artifact, or build the same archive locally with `python3 scripts/package-youtube-desktop.py --client-config /path/to/desktop-client.json`. The archive contains the distributable native app registration. Each recipient signs in separately. User tokens and service-account keys do not belong in the release secret.

For a source checkout, click **Import app configuration…** in the upload dialog and select the team's JSON once. It takes effect immediately and is found on the next launch. Developers can also set `ENCORE_YOUTUBE_CLIENT_CONFIG` to an explicit file path. The lookup order is an existing override, the imported user configuration, then the bundled registration.

# PC client

The Encore Moment PC client (Python, PySide6, GStreamer). It currently contains the **controlled player**: the base that the session, sensing and clip features build on.

> **Summary** — The player supports local video playback, pause, seek, and speed changes. Playback changes produce contract (`contracts/`) `playback_anchor` messages that map reaction capture times to content timecodes. Audio is routed at 48 kHz through `webrtcechoprobe`, allowing echo cancellation (R1) to be added to the same pipeline later.

## What the player does

During a live desktop session, expand **Camera diagnostics** to compare the webcam with the latest frame the detector has acknowledged. [Frame receipts and camera preprocessing](../docs/camera-performance.md)

- Plays a local video file (MP4/H.264+AAC, WebM, MKV, …) with play/pause, seek (slider, ←/→ = ±5 s), speed (0.5–2×) and Space to toggle.
- Sends a **playback anchor** whenever playback changes: opened (paused at 0), play, pause, seek landed, speed change, end of file, and every 10 s while playing. Anchors are `playback_anchor` messages from [`contracts/`](../contracts/README.md). They are shown in the window and can be written to a JSON Lines file.
- **Epochs** follow the contract: a new epoch on every seek and every new file; pause, resume and speed change keep the epoch. `AnchorTracker.map_time(capture_ms)` turns any capture time into `(epoch, content timecode)`, or `None` if no anchor existed yet (contract status `pending`).
- Routes audio through `volume ! webrtcechoprobe` at 48 kHz in the same top-level pipeline, so the microphone branch with `webrtcdsp` can be added there later (Submission B, R1). If the probe plugin is missing, a buffer probe after `volume` copies what is about to be played, and the linear canceller (`player/linear_echo.py`, EM-10) uses that as the reference; the status bar says so.
- Plays saved reaction clips in the same big video area. A clip started from Saved clips, Tonight's Highlights or the event list covers the paused film, with a bar naming the clip and its status and a **■ Back to film** button. While the clip shows, the progress bar, the time, Play/Pause and Space, ←/→ (±5 s) control the clip, and speed is off. The bar covers the whole clip file: the hidden editing margins (5 s before and after) are grey, and two yellow borders mark the part that plays. A click on the bar jumps there. The grips under the bar drag a border into a margin or into the clip, at least 1 s and at most 1:30 long; the new part is saved to the clip index (`trim_ms`) when the grip is let go. The clip's status and gaps stay as recorded. At the end of the part the clip pauses on its last frame; Play starts it again. Only **■ Back to film** or **Stop clip** (or the film starting to play) shows the film again, where it was. The film's pipeline and anchors are not touched, so reaction timecodes are unaffected (`ui/clip_stage.py`, `ui/trim_bar.py`). A clip has two pictures, shown as **Camera** and **Screen** tabs or **Side by side** (the button then reads **Tabs**; the choice stays for the next clip). Screen is the screen recording of the same moments, played silently in step with the clip (`ui/screen_view.py`). Without the player (`--no-player`), clips play under the Saved clips buttons. With `--demo`, the clip index is the repository's `samples/clip_index.json`, so moving a border there changes that file.
- Records the screen for reaction clips, if the user turns on **Record screen** under the camera control (off by default; only during a session; End turns it off). While on, the indicator is red and the whole screen is recorded (X11, `ximagesrc`, 1280 px wide at 10 fps), including this window, notifications and other windows; no system sound. Only the last 35 s, plus what clips still need, is kept on disk. For each saved camera clip, the one-second screen fragments covering the same capture time are joined without re-encoding into `<clip_id>.screen.webm` next to the clip, listed in its row's `screen` and `temp_paths`, so deleting the clip deletes it (R7). The Screen tab or side-by-side view plays it in step with the camera clip. Not on Wayland, Windows or macOS yet; DRM-protected video (e.g. in a browser) records as black (`clips/screen.py`, `clips/screen_map.py`, `ui/screen_panel.py`).
- Downloads a saved clip as MP4, cut exactly to the part between its borders: **Download clip…** under Saved clips, or **⤓ Download** over a playing clip (which uses its borders as they are now, saved or not). H.264 + AAC, so it plays on phones, Windows and macOS. A clip without a screen recording downloads as one camera video. A clip with one downloads either as two files of the same length, `NAME-camera.mp4` (with the room sound) and `NAME-screen.mp4` (silent), or as one video with the camera as a box on the screen: drag the box to place it, and drag its corner, turn the wheel or use the slider to size it; the next download in the run starts from the same place. Moments the screen was not recorded are black. Needs `ffmpeg` with an H.264 encoder (the install line below); without it the buttons are off and say why. Files are written as `.part` and renamed when done, so a cancelled or failed download leaves nothing (`clips/download.py`, `ui/download_dialog.py`).
- Echo cancellation can be turned off and on in the workspace (R12, EM-21). The line under the microphone shows the requested mode, what the newest audio really got (cancelling, warming up, no playback reference, off) and the mode revision sent to the server; see `docs/em-21-aec-mode.md`.

Session start/end and result delivery are in `encore_client/session/` (EM-23, see below). Not included yet: camera/microphone capture, playlists or subtitles.

## Setup (Ubuntu 24.04)

```sh
sudo apt install python3-gi gir1.2-gstreamer-1.0 gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav ffmpeg
python3 -m venv --system-site-packages .venv   # system site packages provide PyGObject
.venv/bin/pip install -r client/requirements.txt
```

`gstreamer1.0-libav` is optional but widens codec support. Without it, H.264 uses `openh264dec`/`vah264dec` and AAC uses `faad` from the other plugin sets.

## Platforms

`encore_client/platform_support.py` makes every OS decision; no other module reads `sys.platform` (`tests/test_platform_support.py` checks this).

| Feature | Linux (Ubuntu 24.04) | macOS |
|---|---|---|
| Live microphone (`--mic`) | Qt at 16 kHz | Native format, resampled with soxr (Qt's 16 kHz path lost ~27% of the audio, #40) |
| Microphone read period | 100 ms (Qt buffer; 500 ms reads sent each chunk ~350 ms late) | Qt buffer 500 ms; read period not measured |
| Audience-camera recorder and clips | GStreamer `v4l2src` | GStreamer `avfvideosrc` (default AVFoundation camera) |
| Screen recording for clips (Record screen) | GStreamer `ximagesrc`, X11 sessions only (not Wayland) | Not available; the Screen switch says so |
| Content player (GStreamer) | Yes | Not set up; use `--no-player` |
| Session, highlights, saved clips, test bench | Yes | Yes |

### macOS webcam and microphone

In Terminal, run these commands from the checkout with a native Python 3.12 environment.
The PyGObject installation puts the GStreamer bindings in the same interpreter as PySide6.

```sh
brew install python@3.12 gstreamer gobject-introspection pkg-config cairo ffmpeg
python3.12 -m venv .venv
.venv/bin/python -m pip install PyGObject -r client/requirements.txt
.venv/bin/python -c 'import gi, AVFoundation; gi.require_version("Gst", "1.0"); from gi.repository import Gst; Gst.init(None); assert Gst.ElementFactory.find("avfvideosrc"), "Missing GStreamer applemedia plugin"'
```

For the project server, run `bash client/tab-demo/run-live.sh` and keep that terminal open.
In a second Terminal in the checkout:

```sh
PYTHONPATH=client .venv/bin/python -m encore_client --no-player --mic --server ws://127.0.0.1:8765
```

For on-device V2, launch the app with `--profile v2 --models FOLDER --face-python PYTHON`. It runs the detector in the app and passes it raw samples through a local queue. [V2 model setup](../docs/app-versions.md#running-the-device-version)

To switch between V1 and V2 without relaunching, give both a server and the V2 models (`--profile v1 --server URL --models FOLDER`). The header then shows **V1 · Server | V2 · On-device**, and the next Start uses the version chosen. Each button says when its version is still loading or unavailable. [Switching versions](../docs/app-versions.md#switching-between-v1-and-v2-in-the-app)
Click **Start session** to authorize the microphone, then **Enable camera** to authorize the webcam.
If access was denied, enable the launching application in **System Settings → Privacy & Security → Camera / Microphone** and relaunch it.
A packaged macOS app also needs `NSCameraUsageDescription` and `NSMicrophoneUsageDescription` in its Info.plist.
To check both paths, trigger a reaction and play the saved WebM with sound in **Saved clips**.

## Run

```sh
cd client
tools/make_test_video.sh samples/test-movie.mp4 30   # clip with an on-screen clock and a beep every second
../.venv/bin/python -m encore_client.player samples/test-movie.mp4 --anchors-out anchors.jsonl
```

Options: `--title` (reported title, default file name), `--session-id`, `--autoplay`, `--audio-sink "fakesink sync=true"` (no sound device).

## Session and result delivery (EM-23)

> **Summary** — Start and end sessions and display reaction events delivered by the server. Messages follow the reference receiver rules in `contracts/`, so duplicate results leave a single event. A dropped connection shows a red "Disconnected" status and its reason. The `fake_server` fixture supplies scripted events for transport tests. Run instructions and reproduction records: [docs/em-23-delivery.md](docs/em-23-delivery.md).

- **Session.** V2 starts an in-process inference worker. In V1, Start opens the result stream `ws://<server>/v1/sessions/<session_id>/stream` and sends the player's newest playback anchor (title and time basis) as soon as it opens; later anchors follow while connected. End turns the microphone off, waits ("Ending…", at most 3 s) until the server has closed every open reaction and acknowledged the controls, then closes the stream, so a reaction in progress at End arrives as FINAL (EM-20).
- **New session after End (R11).** In a live run, **Start session** is enabled again once a session has ended and starts a new session with a new ID, without restarting the app. The microphone and camera are off between sessions; Start turns the microphone on as before, and the camera stays off until it is enabled. Nothing of the ended session carries over: generations, cursor, controls, audio and the event list start empty, and the ended session's unsaved capture is gone. Saved clips and the clip index stay. A `--demo` or `--scenario` run plays one session. Headless, `--sessions N` starts and ends N live sessions one after another. Details: [docs/em-20-reconnect.md](docs/em-20-reconnect.md).
- **Delivery.** Every server message goes through `contracts/reference/encore_contract.py` (loaded, not copied): cursor order, one event per `event_id`, newer revisions only, stale generations refused.
- **Connection status.** Not started → Connecting → Connected → Disconnected (with the reason) or Session ended. A peer that answers nothing for 15 s counts as dropped. While disconnected or reconnecting, results are greyed out as possibly stale.
- **V1 reconnection (EM-20).** A live server session reconnects after a drop (after 1, 2, 5, then every 10 s) with `?after=<last applied cursor>`, re-sends every sensor control unchanged before anything else, then the newest anchor. Audio captured while disconnected is dropped. If the server no longer has the session (it restarted), the session stays disconnected and says so. Scenario runs are not reconnected. Details and tests: [docs/em-20-reconnect.md](docs/em-20-reconnect.md).
- **Sensor controls.** `Session.set_sensor(sensor, enabled)` sends a `control_update` with the next generation (or the device's own, e.g. `CameraController.generation`). A live session turns the microphone on at Start (R11), since new events are only accepted while it is on; controls made before the connection opens are sent first. Everything the PC sends shares one `seq` counter.
- **Local session history.** The desktop GUI and headless client write session lifecycle changes, negotiated codecs, sensor controls and acknowledgements, and accepted OPEN/UPDATE/FINAL revisions to SQLite on the PC. Replayed revisions appear once per session and event. An ordered background writer drains on shutdown. Per-frame data, media bytes and live score samples stay out of the database. The Saved Clips index remains a separate JSON file.
  The default file is `encore-client/sessions.sqlite3` under `$XDG_STATE_HOME` (normally `~/.local/state` on Linux), `~/Library/Application Support` on macOS or `%LOCALAPPDATA%` on Windows. Override it with `--event-db FILE`. For example, open it with `sqlite3` and run `SELECT session_id, event_id, revision, phase FROM session_log WHERE kind='event_update' ORDER BY id;`.
- **Detailed delivery trace.** `--log FILE` additionally writes every step (start, open, in, out, unsent, closed, reconnect, lost, ending, end_wait, end) as JSON Lines. Every session of the run appends to the same file; each one begins with its `start` entry and session ID.
- **Microphone audio.** `Session.send_audio(pcm, capture_ms)` accepts 16 kHz mono PCM16 chunks while the microphone is on and numbers them per generation. V1 encodes each chunk for the WebSocket. V2 hands the PCM and optional RGB frame to the detector through the app’s queue. Audio captured while disconnected is dropped, not sent late. Use `--mic` for live capture or `--mic-wav FILE.wav` for a recording streamed in real time.
- **WebSocket.** `session/ws.py` is a small standard-library RFC 6455 implementation (text and binary frames, ping/pong, close, `wss://`), so nothing new needs installing.

```sh
cd client
# terminal 1: the fake server plays the server side of a sample
../.venv/bin/python -m encore_client.session.fake_server ../contracts/samples/04_duplicate_delivery.json
# terminal 2: player + session panel, playing the PC side of the same sample
../.venv/bin/python -m encore_client.session samples/test-movie.mp4 \
    --scenario ../contracts/samples/04_duplicate_delivery.json --log delivery.jsonl
# or without a window
../.venv/bin/python -m encore_client.session --scenario ../contracts/samples/04_duplicate_delivery.json --headless
```

Fake server options: `--interval` (seconds before each server message, default 0.5), `--drop-after N` (cut the connection after N messages), `--save-audio FILE.wav` (write the audio it receives), `--port`.

To check audio upload, stream a WAV and compare what the fake server saved (convert other files first with `ffmpeg -i IN -ac 1 -ar 16000 -sample_fmt s16 OUT.wav`):

```sh
cd client
# terminal 1
../.venv/bin/python -m encore_client.session.fake_server ../contracts/samples/07_microphone_audio.json --save-audio received.wav
# terminal 2: a live session (microphone on at Start) streaming the file
../.venv/bin/python -m encore_client --headless --session-id ses-sample-07 --mic-wav laugh.wav --timeout 5
```

## Live microphone without the player

On machines without the Ubuntu player (for example macOS), the main window can still run a live session from the PC microphone and show the results in the normal timeline and Highlights:

```sh
cd client
../.venv/bin/python -m encore_client --no-player --mic --local-server loudness
# stricter loudness trigger in a noisy room
../.venv/bin/python -m encore_client --no-player --mic --local-server loudness --trigger laughter=0.6
# or a session server started elsewhere (for example through an SSH tunnel)
../.venv/bin/python -m encore_client --no-player --mic --server ws://127.0.0.1:8765
```

**Microphone on/off (R8, EM-17).** With `--mic` or `--mic-wav`, a control under the sensing line shows the actual microphone state and turns it off and on during a session. Off closes the capture device, stops the upload and sends `control_update` with a new generation, so new events from the old generation are refused on the PC and on the server; an event that was already open is still closed. On opens the device again in a new generation. The camera state is never changed by it. Start turns the microphone on; End closes the device. If the device cannot open, the microphone stays off and the error is shown. While a real microphone is on, 1.5 s of exact silence from it shows a red warning that it is probably muted in the system settings: a quiet room is never exactly zero, and a muted input would let a whole session pass with no reactions detected.

`--local-server loudness` and `--local-server yamnet` start the test bench’s built-in session server. For the fine-tuned V2 models, use `--profile v2` or its alias `--local-server device` with `--models FOLDER`. Add `--face-python PYTHON` for facial reactions. [Model setup](../docs/app-versions.md#running-the-device-version)

Without a player there is no content position, so Start sends a *microphone clock* anchor (`content_id: mic-clock`): timeline times are seconds since Start, and the title says so. Nothing is echo-cancelled (`aec: off`); use headphones if anything else is playing. This is a demonstration path, not the product's capture path (R1).

## Test bench

`python -m encore_client.bench` tries reaction detection without the player, a second terminal or a server account. One window starts a session server inside the app, streams audio from the PC microphone or a file, and shows the model's scores live next to the events the PC receives through the normal contract path.

```sh
cd client
../.venv/bin/python -m encore_client.bench
```

Or, from anywhere, `scripts/encore-bench` in the repository: it finds the checkout's `.venv` and uses YAMNet when TensorFlow is installed there. To start it from the app menu or dock instead, run `scripts/install-bench-shortcut.sh` once (Ubuntu and other freedesktop desktops; `--remove` takes it out). Started that way, its output goes to `~/.cache/encore/bench.log` and a failure shows as a notification.

- **Audio in.** The default microphone, or any audio or video file (whatever ffmpeg reads is converted to 16 kHz mono). Files play at 1×, 4× or 16×, and an event's content time is its position in the file. Nothing is echo-cancelled, so use headphones if anything else is playing. If the input delivers exact silence for 1.5 s, the bench says the microphone is probably muted in the system settings.
- **Server.** Built-in, with the loudness stand-in (any loud sound counts as laughter) or YAMNet; or the URL of a server started separately (`python -m encore_server`, possibly through an SSH tunnel). Scores are visible only with the built-in server; events show either way.
- **Trigger levels.** The detector's level per reaction, applied at the next Start. Results from non-default levels say so in `source.config`, for example `bench gasp=0.30 laughter=0.30 scream=0.20`.
- **Plot.** The last 30 s: each reaction's score (solid), room intensity (dotted), trigger levels (dashed), and every received event as a band from its start to its end.
- **Stop** turns the microphone off first, so the server finishes open events (R8), then ends the session. **Save recording…** keeps the microphone audio of the last run as a contract-format WAV, to replay it with other levels or to share with the model owner.

YAMNet needs TensorFlow in the same environment (about 2 GB installed; the model downloads once on first use):

```sh
../.venv/bin/python -m pip install -r ../server/requirements-yamnet.txt
../.venv/bin/python -m encore_client.bench --model yamnet
```

Other options: `--server URL`, `--file PATH`, `--speed 1|4|16`.

Microphones that cannot supply 16 kHz mono PCM16 use their supported native
format instead. The bench downmixes and resamples it to the contract format
with NumPy and SoXR (included in `requirements-dev.txt` via the client
requirements). Streaming conversion preserves filter state between device
reads and accounts for resampler delay in capture timestamps.

Stop closes the capture device immediately while waiting for final events.
A lost server connection also stops capture, preserves the last recording for
saving, and leaves the disconnect reason visible. Press Start to begin a new run.

## Why a clip has no footage

Highlights, Saved clips and the clip plan show one wording per `reason` code (`REASON_TEXT` in `clips/model.py`):

| Code | Written by | Shown as |
|---|---|---|
| `camera_off` | recorder, clip plan | camera was off |
| `camera_stopped` | recorder, clip plan | camera was stopped during the clip |
| `unknown_camera_generation` | clip plan | camera state unknown |
| `before_camera_activation` | clip plan (partial) | camera turned on late |
| `no_footage` | recorder | no footage was recorded |
| `too_many_pending_clips` | recorder | not recorded: too many clips were waiting |
| `interrupted_capture` | crash recovery (`clips/storage.py`) | recording stopped when the app closed |
| any other text | recorder export errors | `export failed: …`, one line of at most 80 characters |
| none | older index rows | export failed or no footage |

A partial clip lists up to three missing ranges; with more it shows the total (`missing 2.1 s in 59 places`), and Saved clips lists the ranges in its detail view. `tests/test_clip_reasons.py` scans the recorder, recovery and contract sources and fails when a new code has no wording.

## Test

```sh
cd client
QT_QPA_PLATFORM=offscreen ../.venv/bin/python -m unittest discover -s tests -v
```

The session tests (`tests/test_session_delivery.py`) need neither Qt nor GStreamer: `python3 -m unittest tests.test_session_delivery -v`.

The player tests generate their own clips with ffmpeg, play them headless, and check anchors, epochs, positions (±50–250 ms), speed change, end of file, the paused first frame and the window. Set `ENCORE_SCREENSHOT=out.png` to save what the window rendered.

## Layout

| Path | Purpose |
|---|---|
| `encore_client/clock.py` | `monotonic_ms()`: the only clock used for capture times |
| `encore_client/player/anchors.py` | Epochs, anchors, timecode mapping. No GStreamer/Qt, reusable by EM-23 |
| `encore_client/player/pipeline.py` | GStreamer pipeline; `poll()` handles the bus, sends anchors, returns the newest frame |
| `encore_client/player/window.py` | PySide6 window: video view, controls, anchor log |
| `encore_client/session/session.py` | `Session` (connection state, send/receive, delivery log), `event_rows`, `ScenarioDriver`. No Qt |
| `encore_client/session/ws.py` | Standard-library WebSocket transport for server sessions |
| `encore_client/session/device.py` | V2 session worker and its two-chunk media queue |
| `encore_client/session/versions.py` | The V1/V2 switch: which version the next session uses, and V2's background model load |
| `encore_client/session/fake_server.py` | Plays the server side of a contract sample (development only) |
| `encore_client/session/panel.py` | PySide6 panel: Start/End, connection status, event table |
| `encore_client/session/contract.py` | Loads the shared receiver from `contracts/reference/` |
| `encore_client/sensing/wav_mic.py`, `live_mic.py` | Stand-in microphones: a WAV file in real time, or the raw PC microphone (no AEC) |
| `encore_client/bench/` | Test bench: built-in server, live scores plot, events (development only) |
| `tools/make_test_video.sh` | Generates test clips with ffmpeg (nothing copyrighted is committed) |

## Known limits and risks

- **Echo cancellation plugin missing on Ubuntu 24.04.** `gstreamer1.0-plugins-bad` 1.24.2 there does not ship `webrtcdsp`/`webrtcechoprobe`, and no other apt package provides them. R1 needs them: build that plugin from source against `libwebrtc-audio-processing`, use a distribution that packages it, or choose another echo-cancel route (for example PipeWire's echo-cancel module). This decision belongs to R1 (EM-10). Homebrew GStreamer 1.28.9 on macOS lacks them too. `docs/em-10-aec-evaluation.md` measures the alternatives with YAMNet: WebRTC AEC3 (`pywebrtc-audio`) suppresses laughter during playback, while the linear canceller in `encore_client/sensing/linear_aec.py` keeps most of it; the player falls back to it when the plugins are missing.
- Anchor capture time is taken when GStreamer reports the change, without subtracting audio output latency (typically tens of ms). The 10 s heartbeat bounds drift.
- Frames are copied into Qt as RGBx at full resolution. Fine for 1080p; 4K would need GL rendering or downscaling in `VIDEO_CAPS`.
- A paused frame can be about two frames ahead of the reported position because of the sink's one-buffer queue.
- Muting uses −80 dB instead of 0, because `volume=0` makes GStreamer send gap buffers that stop the audio clock.
