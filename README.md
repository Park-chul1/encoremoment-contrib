# Encore Moment: Audience Reaction Capture

<p align="center">
  <a href="https://giphy.com/gifs/OnceInHollywood-leonardo-dicaprio-leo-kd9BlRovbPOykLBMqX"><img src="https://media.giphy.com/media/kd9BlRovbPOykLBMqX/giphy.gif" width="480" alt="Leonardo DiCaprio leans forward in his chair and points at the TV."></a><br>
  <em>By the time you hit record, the moment’s already over.</em>
</p>

<p align="center">CSE406 Software Engineering · Group Encore · Hanyang University</p>

---

## 💁🏻‍♂️ Proposal

Encore Moment captures an audience's reactions while they watch something together. When a viewer laughs, screams, or gasps, it saves the moments before and after the reaction as a clip for review in Tonight's Highlights.

This repository builds Encore Moment as a PC application, the platform where the team can access the camera, microphone, and playback audio that detection needs. The goal is to run the same flow on LG home devices such as a smart TV, the CLOiD home robot, and an LG gram laptop, so that people's reactions can be saved as memories wherever they are captured.

---

## ⚙️ System Architecture

[Current desktop data flows, fine-tuned models and event storage](docs/desktop-runtime.md) · [Model profiles and results](docs/app-versions.md) · [Deployment](deploy/README.md)

**Submission B deployment target**

![Encore Moment System Architecture. The PC sends microphone audio and sampled audience-camera frames to the server. The Kubernetes inference service detects reactions and signals the PC to save a local clip.](docs/images/system-architecture.svg)

The desktop client uses the viewer’s camera and microphone. The camera starts off. When the viewer enables it, the client keeps recent audience footage in a rolling disk buffer and sends sampled camera frames for analysis. The content player provides an echo-cancellation reference so the server can distinguish audience sounds from the soundtrack. With the camera off, microphone-based detection can still add events to the timeline.

The server combines audio and facial cues and sends a timestamped recording signal back to the PC. **OPEN** protects the available footage starting 15 seconds before the trigger. **UPDATE** extends the window on a repeat detection. **FINAL** schedules local export once the post-event footage is available. The default window ends 10 seconds after the trigger.

The target server has a session API, a Redis work queue, an inference worker, and PostgreSQL event storage. Docker Compose on AWS EC2 is the initial deployment target. The same services must also be deployable on a GPU-capable **Kubernetes** cluster under Requirement 13. The dotted EM-29 path shows optional managed PostgreSQL history on Amazon RDS for finalized event metadata. [Submission B specifications](documents/submission-b/sections/specifications.tex) · [EM-29](https://github.com/SWE-encore/encoremoment/pull/15)

For a demonstration, the Chrome prototype substitutes shared-tab audio and frames for the desktop sensors. The native desktop demo uses fixtures for clip review. [Run the prototype](client/tab-demo/README.md) · [Desktop implementation](docs/architecture.md)

<a id="runtime-verification"></a>

### V1 and V2 runtime verification · 2026-12-01

[Team architecture PDF (한국어)](docs/diagrams/Encore_Moment_Team_Architecture.pdf) · [Diagram guide (한국어)](docs/diagrams/architecture-guide.ko.md) · [V1 image](docs/diagrams/v1.png) · [V2 image](docs/diagrams/v2.png) · [Deployment image](docs/diagrams/deployment.png) · [Editable draw.io source](docs/diagrams/encore-moment.drawio)

Both versions use the desktop camera and microphone, the same five reaction types (laughter, scream, gasp, cheering and applause), and the same local clip recorder. The difference is where inference runs. The original figure above shows the Submission B deployment target. The two diagrams below show what the desktop actually connects to.

#### V1 · Remote GPU inference

```mermaid
flowchart TB
    subgraph PC["Viewer's PC"]
        capture["Camera and microphone"]
        session["PySide6 desktop session"]
        buffer["GStreamer rolling disk buffer"]
        clip["Local WebM and JSON clip index"]
        capture --> session
        capture --> buffer --> clip
        session -->|Event capture times| clip
    end
    subgraph POD["RunPod GPU host"]
        ws["Python websockets session server"]
        audio["AST + LoRA · PyTorch CUDA"]
        face["YuNet + ConvNeXt-Tiny · OpenCV and ONNX Runtime CPU"]
        detect["EM-11 reaction rules"]
        ws --> audio --> detect
        ws --> face --> detect
    end
    session -->|WebSocket · WebP samples and Opus audio| ws
    detect -->|OPEN / UPDATE / FINAL metadata| session
    detect -.->|FINAL if history is enabled| db["SQLite outbox → PostgreSQL"]
```

The PC keeps recording-quality footage. The server returns IDs, phases and timestamps so the PC can pin the preceding 15 seconds, extend the window on a repeat trigger, and save through 10 seconds after the last trigger. Control acknowledgements and live diagnostic scores also use the return connection.

#### V2 · On-device inference

```mermaid
flowchart TB
    subgraph PC["Viewer's PC · CPU"]
        capture["Camera and microphone"]
        session["PySide6 desktop session"]
        local["Local detector · loopback WebSocket"]
        audio["TensorFlow YAMNet + trained audio head"]
        face["MediaPipe Face Landmarker + trained face head"]
        event["EM-11 reaction rules"]
        buffer["GStreamer rolling disk buffer"]
        clip["Local WebM and JSON clip index"]
        capture --> session
        capture --> buffer --> clip
        session -->|RGB samples and PCM audio| local
        local --> audio --> event
        local --> face --> event
        event -->|Event metadata| session
        session -->|Event capture times| clip
    end
```

| Path | Evidence | Remaining demonstration |
|---|---|---|
| V1 remote inference | On an RTX 4000 Ada, the team's AST LoRA and ConvNeXt weights passed checksum checks. Both health probes returned HTTP 200. A fixed face and recorded laugh sent over the Pod's loopback WebSocket produced OPEN, UPDATE and FINAL. Reconnect replay returned one final event. | Run the presentation laptop's camera and mic through its SSH tunnel and reopen the resulting local WebM. Ubuntu recorder tests already saved and decoded WebMs for raw and MJPEG camera inputs. |
| V2 on-device inference | Both team exports and the public Face Landmarker matched the device profile hashes. On local CPU, a 10 fps fixed face and recorded laugh produced one OPEN → UPDATE → FINAL event, three desktop SQLite revisions and one ready VP8/Opus WebM. The selected window was 30 s. Face detection was present in 87/87 analysis windows with zero audio drops. | Run the presentation hardware. A 25 fps replay produced 20 ms coverage gaps and a partial clip. GStreamer decoded the ready file. FFmpeg returned success with an Opus packet-header warning. See the [device test and Kaggle sources](docs/diagrams/architecture-guide.ko.md#v2-실모델로-로컬-클립-저장-확인--2026-12-01). |
| PC storage | Both profiles save WebM files with a JSON clip index and journal accepted revisions in desktop SQLite. One event produced OPEN, UPDATE and FINAL at cursors 1, 2 and 3. | The desktop journal is in main through [PR #88](https://github.com/SWE-encore/encoremoment/pull/88). `--log PATH` also records a JSON Lines trace. |
| Server storage | With history enabled, a SQLite outbox retries FINAL delivery to PostgreSQL. In a storage test using a deterministic audio detector and an isolated PostgreSQL 18.6 instance, `reaction_events` contained one FINAL row whose JSON exactly matched the desktop SQLite FINAL. | The RunPod demo ran with history disabled. Configure the PostgreSQL connection and enable `--record-history` to retain FINALs there. |
| Deployment | The verified RunPod service used three Python environments and a 50 GB volume. Team `main` contains Docker Compose and Kubernetes definitions. | The fine-tuned V1 container overlays were checked in the integration build. A live GPU Kubernetes rollout is pending. |

On the same 12-second fixed-portrait/laughter input, the V1 client sent **4,537,091 B** with RGB + PCM, **540,587 B** with JPEG Q85 + PCM and **96,984 B** with WebP Q87 + Opus at 24 kbps. WebP + Opus reduced the binary message payload by **82.06% versus JPEG + PCM**. All three runs delivered the laughter event with zero dropped audio chunks. The face-detected flag appeared in 23, 23 and 18 of 23 analysis windows respectively. These counts describe this fixture. The byte totals exclude control messages and network framing.

**Running the profiles.** From the repository root, with the model folders and Python environments prepared, use the commands below. Enable the camera in the desktop UI to exercise face inference and clip export. [Model files and environment setup](docs/app-versions.md) · [PostgreSQL setup and restart check](deploy/README.md) · [Event schema and primary key](server/sql/001_reaction_events.sql)

```sh
# V1: use the SSH user, host and port shown by your GPU provider.
ssh -N -L 8765:127.0.0.1:8765 -p "$SSH_PORT" "$SSH_USER@$SSH_HOST"
# On the PC, in another terminal while the tunnel is open:
PYTHONPATH=client .venv/bin/python -m encore_client --profile v1 --no-player --mic --server ws://127.0.0.1:8765

# V2: run the CPU detector on the PC. The desktop Python must include the YAMNet dependencies.
PYTHONPATH=client .venv/bin/python -m encore_client --no-player --mic --local-server device \
  --models "$PWD/models-device" --face-python "$PWD/.venv-face/bin/python"
```

---

## 📹 Video
**Demo video coming soon.**

<!-- Replace VIDEO_ID with the YouTube video ID once the demo is uploaded.
<a href="https://www.youtube.com/watch?v=VIDEO_ID">
  <img src="https://img.youtube.com/vi/VIDEO_ID/maxresdefault.jpg" alt="Watch the demo video" width="100%">
</a>
-->

---

## 📑 Documentation

[Encore Moment_blog](https://app.notion.com/p/LG-Encore-Moment-427f3ee262f481d0a12dca4850f76097)

To build a submission PDF, install a LaTeX distribution with `latexmk`, then run `cd documents/submission-b && latexmk -pdf main.tex` (or `submission-a`). Alternatively, upload the complete ZIP to Overleaf and select `submission-b/main.tex` as the main document. GitHub publication is separate from the course LMS submission and printed copy.

---

## 👨🏻‍💻 Team Members

| Name | Organization | Email |
|------|---------------|-------|
| Chul Park | Department of Information Systems, Hanyang University | [parkchul1@hanyang.ac.kr](mailto:parkchul1@hanyang.ac.kr) |
| Pavel Kim | Department of Information Systems, Hanyang University | [skydish@hanyang.ac.kr](mailto:skydish@hanyang.ac.kr) |
| Soyeon Seol | Department of Information Systems, Hanyang University | [ssy050915@hanyang.ac.kr](mailto:ssy050915@hanyang.ac.kr) |
| Yujeong Heo | Department of Information Systems, Hanyang University | [gjdbwjd03@hanyang.ac.kr](mailto:gjdbwjd03@hanyang.ac.kr) |

---

## 🚀 Quick Start

Run commands from the repository root unless noted otherwise. The full player targets **Ubuntu 24.04 / Python 3.12 / PySide6 6.8.3 / GStreamer 1.24**.

```bash
sudo apt update
sudo apt install python3-venv python3-gi gir1.2-gstreamer-1.0 \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-libav ffmpeg libegl1 libopengl0 libxcb-cursor0
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
cd client
../.venv/bin/python -m encore_client --demo
```

Use **Open video** to open the original content, then click **Start session**.
`--demo` automatically starts a local fake server and replays the duplicate-delivery fixture.
The event table retains one `evt-0004` row; it also appears in Highlights when its phase becomes FINAL.
The Saved clips tab reads a separate sample index. These sample clips are not recordings of the live events.
End preserves the current records. Restart the app to create another session; starting a new session in the same window is future work.

To generate and open a test video, run from the repository root:

```bash
bash client/tools/make_test_video.sh client/samples/test-movie.mp4 30
cd client
../.venv/bin/python -m encore_client samples/test-movie.mp4 --demo
```

Windows supports contract and UI development mode. Validate the full GStreamer player on Ubuntu.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
cd client
..\.venv\Scripts\python -m encore_client --demo --no-player
```

To check contract delivery without a window, run `python -m encore_client --demo --headless` from `client/`, using the virtual environment's Python.
To try reaction detection with your microphone or an audio file, run `scripts/encore-bench` (the test bench in [client/README.md](client/README.md)); `scripts/install-bench-shortcut.sh` adds it to the Ubuntu app menu.
Select another fixture with `--scenario ../contracts/samples/05_camera_off.json`.
`--scenario` alone connects to an external fake server; adding `--demo` starts the built-in fake server.
For the session server, start it as described in [server/README.md](server/README.md) and keep the default `--server ws://127.0.0.1:8765` (through an SSH tunnel for a remote host), or use `--server wss://host`. It serves `/v1/sessions/<session_id>/stream`.
In normal mode, Start becomes available after the video's first playback anchor is ready.
Use `--clip-index /path/index.json` to select a saved clip index.
The default is `artifacts/clip_index.json` in normal mode and `samples/clip_index.json` in demo mode.

---

## 📁 Repository Layout and Responsibilities

```text
contracts/                  Shared PC/server message contract, fixtures, reference receiver, tests
server/
  encore_server/            Session server, YAMNet and optional face/audio fusion
  tests/                    Detector, session, YAMNet, and client-to-server tests
client/
  encore_client/
    __main__.py             Common entry point and demo server lifecycle
    player/                 GStreamer content playback, position, epochs, and anchors
    session/                WebSocket, session state, delivery/deduplication, fake_server
    bench/                  Test bench: built-in server, live model scores, received events
    clips/                  Saved clip index model, list, and local preview
    sensing/                Camera state model; real device adapters are future work
    ui/                     Integrated workspace, Highlights, shared display helpers
  tab-demo/                 Chrome demo entry point and launcher
    sensing/                PCM capture worklet and face-frame selection
    clips/                  Clip intervals, disk buffer, WebM assembly and saved clip lookup
    tests/                  Clip policy, codec and browser playback checks
  tests/                    Native client unit, delivery, UI, and real media tests
  tools/                    Test video generation
  docs/                     Existing EM-23 delivery validation records
samples/                    Synthetic videos and sample index for the clip UI
scripts/                    Sample regeneration, test bench launcher and app-menu shortcut
documents/                  Submission sources, PDFs, and source archives
docs/                       Current architecture, integration decisions and the R1-R11 acceptance record
.github/                    PR template and Ubuntu CI
artifacts/                  Local run outputs, excluded from version control
```

See [architecture.md](docs/architecture.md) for the current data flow and boundaries for future work.
The [R1–R11 acceptance record](docs/em-28-acceptance.md) lists what `main` passes today, with commands, and what is still open by owner.
`server/` is a first session server: sessions in memory, YAMNet in the same process. Its README lists what is not done yet.
`inference/` is a planned component required by the design, **not an implemented service**.
The [EC2 model setup](deploy/models/README.md) installs YAMNet and MediaPipe Face Landmarker
on a shared host for command-line inference testing; it does not run the session server.
This integration does not add empty service skeletons or invent new APIs.

---

## 📊 Current Behavior and Remaining Work

The table below records the earlier desktop integration milestone. For the current V1, V2 and database checks, see [Runtime verification](#runtime-verification).

| Component | Current behavior | Remaining work |
|---|---|---|
| Contract | encore.v1 schema, six fixtures, delivery ordering, deduplication, generation handling | Media upload contract and review of draft decisions |
| Content player | Open, play/pause, seek, speed, anchors | Real AEC/sensor pipeline integration and output latency correction |
| Session | WebSocket connection, event delivery, reconnection that resumes after the last result and re-sends controls first, End that waits for open reactions to finish (EM-20), logs | Real server session API, persistence (EM-29) |
| UI | Received event timeline, FINAL events ranked by intensity in Highlights, saved clip review | Event-to-exported-clip links, deletion, new sessions in the same window |
| Sensing state | Camera/microphone capture shown as Off and unavailable; camera state model retained | Device callbacks and control contract integration |
| Clips | Playback offered only for ready/partial entries with a real, nonempty file | EM-2 buffering, FFmpeg generation/verification, SQLite index |
| Server/AI | Session server: control acks, YAMNet reaction events with content timecode, replay from a cursor, in memory. fake_server still replays fixtures | Threshold tuning on real audience audio, Redis/PostgreSQL, session HTTP API and authentication, separate inference workers, deployment |

A `ready` index entry assumes that export has already validated the file. The UI's existence and size checks alone do not guarantee successful decoding.
When the GStreamer echo probe is missing, the player reports it as unavailable. This must not be interpreted as completed AEC support.
The server uses YAMNet, the team's 2026-11-05 decision recorded in the contract README; the design document still names PANNs. The model sits behind a one-function adapter (`server/encore_server/models.py`), so changing it changes no message.

---

## 🤝 Team Workflow

[![Encore Moment’s one-week sprint from Jira planning through GitHub review, with the team's Slack channels, developer workstations and Tailscale access to AWS EC2.](docs/images/team-workflow.webp)](docs/images/team-workflow.webp)

We track sprint work in Jira and discuss blockers in Slack. Each feature branch goes through a GitHub pull request. The diagram follows the event contract from its Jira ticket to the merged change and shows how developers reach the shared EC2 host. [Event contract PR #1](https://github.com/SWE-encore/encoremoment/pull/1) · [EC2 setup PR #6](https://github.com/SWE-encore/encoremoment/pull/6) · [Team access guide](deploy/models/TEAM_ACCESS.md)

**Use main as the shared baseline, short-lived feature branches for work, and main as the PR base.**
Do not create a branch for every file edit. A reviewable task can contain multiple commits, with review fixes added to the same branch.
Official documents and READMEs are written in English. Team discussions, PR descriptions, and review comments are written in Korean.

```bash
git switch main
git pull --ff-only origin main
git switch -c feat/EM-number-short-description
# After editing, run tests from the repository root
python -m pytest -q
git add <changed-files>
git commit -m "EM-number: purpose of the change"
git push -u origin feat/EM-number-short-description
# Open a PR on GitHub with base: main
```

- Record the owner, requirement number (R-number), acceptance criteria, and reviewer in the Jira EM ticket/issue. Default to one active implementation task per person.
- Do not append new work to `player/minimal-player` or `em-1/event-contract`. After the integration PR merges, create new branches from the latest main.
- Merge a small prerequisite contract/interface into main first. If dependent PRs are unavoidable, document their bases and merge order, then **explicitly check/change the base to main** after the prerequisite merges.
- If main changes during development, run `git fetch origin`, then `git merge origin/main` on the work branch. Resolve conflicts and rerun tests. Avoid force-pushing shared branches.
- Explain the change, how to run it, test results, and unimplemented features in the PR. Merge after one teammate reviews it and `Client integration` passes. Device/GPU features also require evidence from the corresponding hardware.
- Squash and merge ordinary task PRs, then delete their branches. **For this initial integration PR, use Create a merge commit to preserve the original branch histories.** Delete the old branches only after confirming the integration.
- A repository administrator configures main protection (one reviewer, required CI, restricted force pushes) and automatic branch deletion after merge. This document does not change GitHub settings automatically.
- Add feature code to the relevant package; do not create another standalone app or duplicate Session state. Update the schema, fixture, receiver, and consuming code in the same PR when changing the contract.
- Keep fixtures/fake servers distinct from real features. Passing model tests does not establish that real capture or inference is complete.

The following boundaries follow the roles in the design document; changes require team agreement:

| Owner | Primary scope | Shared review areas |
|---|---|---|
| Soyeon Seol | UI, Highlights, clip review | Session and actual device state display |
| Pavel Kim | Server sessions, records, result stream | contracts and session integration |
| Yujeong Heo | AEC, audio inference, intensity evaluation | Player audio reference and input/result contracts |
| Chul Park | Media buffering, transport, deployment, integration | clips, sensing, common entry point, CI |

The design document does not yet assign facial analysis to an owner. Assign an owner in the ticket before implementation.

---

## ✅ Validation

`python -m pytest -q` collects both the unittest-based contract/session tests and pytest-based clip tests.
Windows may skip eight GStreamer-related tests. Ubuntu CI first checks the real media dependencies, then runs the player tests as well.
GUI tests run offscreen and do not replace validation with real speakers, cameras, or microphones.
Regenerate sample videos with `python scripts/make_samples.py` from the root (FFmpeg required).
