# Encore Moment

<img src="docs/images/encore-moment-banner.webp" width="100%" alt="Encore Moment. Too late to hit record? Got the last 15s. An opera patron calls for an encore.">

A laugh on the couch is usually over by the time someone reaches for a phone. Encore Moment uses the room’s camera and microphone to save that reaction, including the 15 seconds leading up to detection.

Two questions shaped the design. How can we tell a laugh in the room from one on the soundtrack? And how little audio and video can we send to a server and still catch the reaction? We built two versions on PC to explore those questions. One sends small samples to a server. The other runs entirely on the viewer’s PC. We’d like to bring the same experience to LG smart TVs and CLOiD.

<p align="center"><a href="#how-it-works">How it works</a> · <a href="#models">Models</a> · <a href="#results">Results</a> · <a href="#tradeoffs">V1 vs V2</a> · <a href="#quick-start">Quick start</a></p>

<a id="what-it-does"></a>

## 💁🏻‍♂️ What It Does

While a film plays in our desktop player, Encore Moment listens to and watches the room. When someone **laughs, screams, gasps, cheers or applauds**, it saves the room from **15 seconds before** the reaction to **10 seconds after** it, for review in **Tonight's Highlights**.

<p align="center">
  <a href="https://giphy.com/gifs/OnceInHollywood-leonardo-dicaprio-leo-kd9BlRovbPOykLBMqX"><img src="https://media.giphy.com/media/kd9BlRovbPOykLBMqX/giphy.gif" width="160" alt="Leonardo DiCaprio leans forward in his chair and points at the TV."></a><br>
  <em>By the time you hit record, the moment’s already over.</em>
</p>

**Two versions, one app.** Both share the detector rules, the event format and the recording code. They differ only in where the models run:

- **V1 · server-assisted:** every 0.5 s the PC sends a small frame and compressed audio to larger models on an AWS GPU.
- **V2 · on-device:** smaller models run on the PC’s CPU, and nothing leaves the computer.

In both, the models only decide *when*; the PC cuts the clip from its own full-quality recording. Because the film plays through our player, its soundtrack gives the echo canceller a reference for removing the film’s sound from the microphone signal ([echo cancellation study](docs/em-10-aec-evaluation.md)).

---

<a id="how-it-works"></a>
<a id="architecture"></a>

## ⚙️ How It Works

### V1 · Server-assisted

![V1 architecture. The PC sends Opus audio and WebP frames through a private WebSocket tunnel to the AWS session server. It receives reaction events and saves clips from its local recording.](docs/images/architecture-v1-runtime.png)

Every 0.5 s the client takes a 320×180 frame and 16 kHz mono audio, compresses them to WebP and Opus, and sends them over a WebSocket. The session server hands each scoring job through Redis Streams to one inference worker: AST scores the sound on the GPU, YuNet finds faces on the CPU and ConvNeXt scores them on the GPU. The server combines the scores and sends reaction events back to the PC.

### V2 · On-device

![V2 on-device architecture. The desktop feeds raw samples to the CPU detector through a two-chunk queue. Reaction events select footage from the local recording.](docs/images/architecture-v2-runtime.png)

Each microphone chunk, paired with a 320×180 frame when the camera is on, goes into a queue inside the app. A background thread runs YAMNet on the audio and a MediaPipe helper process on the face, and returns events to the app. The queue holds two waiting chunks; if the CPU falls behind, a new chunk replaces the oldest one, which the detector treats as a gap.

### From scores to a reaction

A reaction opens on **strong sound** alone, or on **weaker sound that a matching face backs up within 5 s**: a laughing face for laughter, cheering and applause, a startled face for scream and gasp. A face never opens a reaction on its own and never decides which one it is. Each version has its own levels, tuned for its models ([rules and levels](docs/app-versions.md#reactions-and-rules)).

### From reaction to clip

**OPEN** keeps the footage from 15 s before the trigger. **UPDATE** (the same reaction detected again) moves the end to 10 s after that detection, and overlapping clips merge. **FINAL** ends the event, and the PC writes the WebM once the footage after it has been recorded. Example: a laugh at 1:40 saves 1:25–1:50; another at 1:44 extends it to 1:25–1:54.

- A clip is at most **1:30**. A longer reaction continues in a linked part that starts where the previous one ends and is at least 0:15 long ([clip rules](contracts/README.md)).
- Each file keeps 5 s of hidden footage at both ends, so its borders can be widened during review.

| Where | Store | Contents |
|---|---|---|
| Viewer's PC | WebM files + JSON clip index | The clips and their status |
| Viewer's PC | `sessions.sqlite3` (`session_log`) | Session, controls, every event revision (OPEN, UPDATE, FINAL) |
| V1 server | SQLite outbox → Amazon RDS PostgreSQL `reaction_events` | One row per finalized event. **No audience media** |

[Runtime data flow](docs/desktop-runtime.md) · [Architecture guide (Korean)](docs/diagrams/architecture-guide.ko.md) · [Message contract](contracts/README.md)

---

<a id="models"></a>
<a id="fine-tuning"></a>

## 🧠 Models and Fine-tuning

We started from the off-the-shelf models in the Submission B design: published **YAMNet** for sound and **MediaPipe’s smile score** for faces. They found fewer than half of the laughs, and the original server did not listen for cheering or applause.

**Why AST and ConvNeXt for V1.** The V1 server has a GPU, so it can afford larger models. For sound we chose **AST** (Audio Spectrogram Transformer): as published, it already ranked laughter and screams better than YAMNet in our comparison ([EM-11](docs/em-11-model-comparison.md), section 6). For faces, **YuNet** finds and aligns each face, even far from the camera, and **ConvNeXt-Tiny** scores its expression; it ranked expressions better than MediaPipe in every condition we tested ([face study](docs/face-models.md)). V2 must run on a CPU, so it keeps **YAMNet** and **MediaPipe Face Landmarker**.

We fine-tuned all four models in **Kaggle Notebooks** on public datasets:

| Version · input | Base model | What we trained | Training data | Notebook |
|---|---|---|---|---|
| V1 · sound | AST (Audio Spectrogram Transformer), ≈87 M parameters | LoRA (rank 6) on query/value in all 12 layers + a new 6-way output layer: **225,798 trainable numbers (0.26%), a ~1 MB file** | FSD50K, extra Freesound gasps, VocalSound negatives, Zeroth-Korean speech mixed behind clips | [`em11-ast-finetune`](server/tools/kaggle/em11-ast-finetune.ipynb) |
| V1 · face | YuNet (finds faces) + ConvNeXt-Tiny | Every ConvNeXt layer, on YuNet-aligned 112 px faces | FER2013 + FER+ labels, CelebA, RAVDESS, GRID | [`em-face-convnext`](server/tools/kaggle/em-face-convnext.ipynb) |
| V2 · sound | YAMNet, 3.7 M parameters | Only the output layer, on frozen YAMNet embeddings (14 epochs) | FSD50K development set | [`em11-finetune`](server/tools/kaggle/em11-finetune.ipynb) |
| V2 · face | MediaPipe Face Landmarker | A small network on its 52 blendshapes + 3 head-pose values: **1,858 weights** | Same face data and splits | [`em-face-mediapipe`](server/tools/kaggle/em-face-mediapipe.ipynb) |

Both face models give two scores, `laugh` and `startled`. Every level was chosen on development clips and validation people only; the results below use clips and people kept out of both training and tuning, processed the way the server sees them.

[Audio study (EM-11)](docs/em-11-model-comparison.md) · [Face study](docs/face-models.md) · [Model files and setup](docs/app-versions.md#the-model-files)

---

<a id="results"></a>

## 📊 Results: What Fine-tuning Bought Us

### Sound: reactions found on evaluation clips (strong sound alone)

| Reaction | Off-the-shelf YAMNet | **V1 · AST + LoRA** | **V2 · YAMNet + head** |
|---|---|---|---|
| Laughter (236 clips) | 104 (44%) | **170 (72%)** | 135 (57%) |
| Scream (113) | 78 (69%) | **84 (74%)** | 74 (65%) |
| Gasp (43) | 22 (51%) | **32 (74%)** | 27 (63%) |
| Cheering (85) | 44 (52%)\* | **74 (87%)** | 54 (64%) |
| Applause (100) | 58 (58%)\* | **81 (81%)** | 69 (69%) |
| **All five (577)** | **306 (53.0%)** | **441 (76.4%)** | **359 (62.2%)** |

\* The original server did not detect cheering or applause; these cells use levels chosen with the study’s rule ([EM-11](docs/em-11-model-comparison.md), section 6), so these two rows compare only roughly. On laughter, scream and gasp all three models work at the same false-event budget.

- **V1 finds 23.4 points more** (53.0% → 76.4%); laughter rises from 44% to 72% (p < .0001). At the baseline’s false-event budget it opens far fewer false screams and gasps (113 → 37, 215 → 100), and slightly more false laughs (98 → 104).
- **V2 gains 9.2 points** (53.0% → 62.2%) with the same network and the same 6 ms per window as the published YAMNet; laughter rises from 44% to 57% (p < .0001). It also opens fewer false events than the baseline on all three original reactions (laughter 98 → 74, scream 113 → 55, gasp 215 → 175).

### Face: laughing faces found vs. false opens (people never seen in training)

| Model | Laughing faces found (of 256) | False opens (of 2,304) |
|---|---|---|
| Off-the-shelf MediaPipe smile | 175 (68%) | 647 (28%) |
| **V1 · ConvNeXt-Tiny** | **231 (90%)** | 426 (18%) |
| **V2 · MediaPipe + head** | 139 (54%) | **239 (10%)** |

Both face models cut false opens (−34% and −63%). V1 also finds more, including faces far from the camera, where MediaPipe finds a face in only 1% of frames. V2 finds fewer, which we accept: because a face only backs up a sound, a wrong face is the more expensive error.

---

<a id="traffic"></a>

## 🗜️ Traffic: What Compression Saves

The detector needs only what a person would need to judge a reaction: a small frame every 0.5 s and mono speech-band audio. Everything else stays on the PC. We sent the same 12-second input (a fixed portrait and a recorded laugh) through the real client and server with each payload:

| Payload (V1) | Uploaded per 12 s | Bitrate | Per hour | 2-hour movie | vs. raw | Face found (of 23 windows) |
|---|---|---|---|---|---|---|
| Raw RGB + PCM16 | 4,537,091 B | 3.02 Mbps | 1.36 GB | 2.72 GB | — | 23 / 23 |
| JPEG Q85 + PCM16 | 540,587 B | 360 kbps | 162 MB | 324 MB | −88.1% | 23 / 23 |
| **WebP Q87 + Opus 24 kbps** (default) | **96,984 B** | **64.7 kbps** | **29 MB** | **58 MB** | **−97.9%** | 18 / 23 |
| WebP Q75 + Opus 24 kbps (`--webp-quality 75`) | 66,888 B | 44.6 kbps | 20 MB | 40 MB | −98.5% | not evaluated |
| **V2 on-device** | **0 B** | — | **0** | **0** | **−100%** | — (local inference) |

```mermaid
xychart-beta
    title "Upload per hour of viewing (MB)"
    x-axis ["Raw RGB+PCM", "JPEG+PCM", "WebP Q87+Opus", "WebP Q75+Opus", "V2 on-device"]
    y-axis "MB per hour" 0 --> 1400
    bar [1361, 162, 29, 20, 0]
```

- **WebP + Opus is 82.1% smaller than JPEG + PCM.** All three V1 runs delivered the same laughter event (OPEN → UPDATE → FINAL) with zero dropped audio chunks.
- **What it cost:** the face detector found a face in 18 of 23 windows instead of 23. That is why Q87 is the default and Q80/Q75 are opt-in.
- Codecs are negotiated separately, so a peer without WebP or Opus falls back to JPEG/RGB or PCM instead of failing. A moving scene measured 124,976 B per 12 s at Q87 (≈37 MB/h). [Upload study](docs/v1-upload-quality.md)

---

<a id="tradeoffs"></a>

## ⚖️ V1 vs V2: What We Gave Up for What

| | **V1 · Server (AWS EC2 GPU)** | **V2 · On-device (CPU)** | V2 relative to V1 |
|---|---|---|---|
| Sound recall, five reactions | **76.4%** (441/577) | 62.2% (359/577) | **−14.2 pp** (−82 clips) |
| Laughter recall | **72%** | 57% | −15 pp |
| Face: laughing faces found | **90%** | 54% | −36 pp |
| Face: false opens | 18% | **10%** | **−44% false opens** |
| Upload while watching | 64.7 kbps, ≈29 MB/h | **0 B** | **−100%** |
| Audience data leaving the home | Compressed samples (no recordings) | **None** | Strongest privacy |
| Works offline | No | **Yes** | |
| Running cost | One GPU instance (`g4dn.xlarge`) + a small RDS instance | **None** | |
| Model update | Swap files on the server once | Ship to every device | V1 easier |
| Fits LG TV / CLOiD | No | **Designed to** (not yet ported) | |

**The trade in one sentence:** V2 gives up about **14 points of sound recall and 36 points of face recall**, and in return sends **zero bytes**, needs **no GPU**, works **offline**, and opens **44% fewer false face matches**. Both still beat the off-the-shelf baseline (53.0% sound recall). We kept both because they suit different deployments: V1 where a home has bandwidth and the service runs a GPU, V2 where the device is the product.

<a id="on-device"></a>

### Why V2 must fit LG hardware

The goal is to run where people actually watch together: an **LG smart TV**, the **CLOiD home robot** or an **LG gram** laptop. None of them has a datacenter GPU.

| Target | Processor (public information) | What it means for us |
|---|---|---|
| LG OLED evo 2026 (C6, G6, W6) | **α11 AI Processor 4K Gen3**; LG reports a 5.6× NPU gain over the 2025 α9 Gen8 | LG uses that NPU for picture and sound, so a third-party detector should plan on the Arm CPU left beside webOS |
| Earlier LG OLED (2024) | α9 family on a **quad-core Arm Cortex-A78 + Mali-G510** | A realistic floor for installed TVs: four mobile-class cores, no CUDA |
| LG CLOiD (CES 2026) | An LG chipset in the head; model and specifications unpublished | Shared with LG’s own robot models, so a reaction detector must be a small guest |

| | V1 · server models | V2 · on-device models |
|---|---|---|
| Sound | AST, ≈87 M parameters: **141 ms per window on 2 CPU threads**, 11 ms on a T4 | YAMNet, 3.7 M parameters: **6.1 ms per window on 2 CPU threads** (23× faster) |
| Face | YuNet + ConvNeXt-Tiny (`convnext.onnx` ≈110 MB): 24–71 ms on 2 CPU threads | MediaPipe Face Landmarker + a 1,858-weight head (a few dozen KB) |
| Budget per 0.48 s window | Too heavy for a shared TV CPU | Fits with room to spare on a desktop CPU |

We have **not** run V2 on a TV or on CLOiD yet. YAMNet is a MobileNet that ports routinely to mobile NPUs and both team heads are tiny, so V2 is the version we would port first. An int8 AST that may let V1 run on a CPU, and moving V1’s face model onto the GPU, are measured in [app versions](docs/app-versions.md#speed-int8-ast-on-a-cpu-convnext-on-the-gpu-2026-12-03).

---

<a id="decisions"></a>

## 🧭 Decisions We Argued About

Each row was a real fork in the project. The linked documents keep the measurements that decided it, including the ones that went against us.

| Question | What we tried | What we chose, and why |
|---|---|---|
| Server or device? | One server design (Submission B) | **Both, sharing the reaction rules and event format.** `--profile v1` uses the remote GPU, `--profile v2` the local CPU. The desktop records the clips in either mode |
| Fine-tune all of YAMNet or only its head? | `yamnet-full` and `yamnet-head` | **Head only.** Full fine-tuning found more laughs (65%) but opened *more* false laughs (132 vs 98) and screams (189 vs 113). The head was the only variant that beat the baseline on both recall and false events |
| Is AST worth it? | AST as published lost much of its advantage on our 0.975 s windows (gasp AP .341 vs .482 on whole clips) | **LoRA on the short window**, plus Freesound gasps and Korean speech behind clips. Our **first run failed** our own bar (fewer screams, p = .009) because its thresholds came from one fold with 12 gasp clips. We trained four more fold models so that every dev clip was scored by a model that never saw it, and chose thresholds on all of them. The second run passed except for one condition (104 vs 98 false laughs), which we accepted and recorded |
| Which face model? | ConvNeXt-Tiny, a network on MediaPipe values | **Neither passed the bar we set before running them.** We use them because they open wrongly far less than MediaPipe’s smile, and a face may only back up a sound, never open a reaction |
| How small can the upload be? | RGB → JPEG → WebP + Opus, Q87/Q80/Q75 | **WebP Q87 + Opus 24 kbps by default.** Q75 saves another 31%, but its effect on expression accuracy is unmeasured, so it stays opt-in |
| Where do clips live? | Server-side storage in early drafts | **Only on the PC.** The server returns timestamps, not media. Its history in Amazon RDS stores FINAL metadata only |
| How do we avoid fooling ourselves? | — | Thresholds chosen on dev clips and validation people only. Where evaluation clips were looked at, the report says so. Licences (FSD50K partly, CelebA, RAVDESS: non-commercial) are flagged before any use outside the course |

---

<a id="runtime-verification"></a>

## ✅ Verification

| Check | Result |
|---|---|
| Tests (2026-12-07) | 773 passed, 5 skipped (client: 383 passed, 2 skipped). The skipped Redis and PostgreSQL tests pass against real databases. CI runs `Client integration` and `Server deployment smoke` on Ubuntu |
| V1 server path, locally (2026-12-07) | Started as on AWS (`--profile server --redis-inference --record-history`) with local Redis 7 and PostgreSQL 16, and the team’s AST and ConvNeXt weights on a CPU. 15 recorded clips sent at real-time pace as WebP + Opus produced 28 laughter events, the same as scoring them directly. All 28 FINALs in PostgreSQL matched what the PC received |
| V2 in-process queue (2026-12-07) | The same 15 clips at real-time pace: 778 chunks, 0 dropped, a face in 759 of 763 frames |
| V1 on a GPU (RunPod, before AWS) | Team weights passed checksum checks on an RTX 4000 Ada; `/livez` and `/readyz` returned 200; a recorded laugh produced OPEN → UPDATE → FINAL. Median inference at Q87: sound 13.5 ms, face 46.2 ms (ConvNeXt then ran on the CPU) |
| V2 recording (2026-12-01) | With the trained V2 models at 10 and 25 fps, each 30-second run saved a ready WebM that decoded, three SQLite revisions, and faces in 87/87 windows |
| Storage | PostgreSQL 18.6 held one FINAL row whose JSON exactly matched the PC’s SQLite FINAL |

<details>
<summary>Evidence for each runtime path</summary>

| Path | Evidence |
|---|---|
| V1 on AWS | Each rollout sends a labelled laugh inside the cluster, expects a laughter FINAL from `ast-lora`, then reads the same FINAL from RDS over verified TLS (`deploy/aws-v1/verify.py`). |
| V1 server path, locally | `/livez` and `/readyz` returned 200 once the worker’s Redis heartbeats named both models. The queues ended with 0 pending after 793 sound jobs and 778 face jobs. |
| V1 remote inference (RunPod) | Over the Pod’s loopback WebSocket, a fixed face and recorded laugh produced OPEN, UPDATE and FINAL. Reconnect replay returned one final event. |
| V2 in-process queue | Since December 4 the app calls the detector directly: no socket and no listener. With the trained CPU models, recorded clips reach OPEN, UPDATE and FINAL with zero dropped chunks. |
| PC recording | Both profiles save WebM files with a JSON clip index and journal accepted revisions in desktop SQLite at cursors 1, 2 and 3. GStreamer decoded both tracks of the December 1 runs ([details, Korean](docs/diagrams/architecture-guide.ko.md#v2-실모델로-로컬-클립-저장-확인--2026-12-01)). `--log PATH` also records a JSON Lines trace. |
| Server storage | A SQLite outbox retries FINAL delivery to PostgreSQL. With a deterministic audio detector and an isolated PostgreSQL 18.6, `reaction_events` held one FINAL row matching the desktop’s. |

</details>

---

<a id="quick-start"></a>

## 🚀 Quick Start

The full player targets **Ubuntu 24.04 · Python 3.12 · PySide6 6.8.3 · GStreamer 1.24**. Run from the repository root.

```bash
sudo apt update
sudo apt install python3-venv python3-gi gir1.2-gstreamer-1.0 \
  gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad gstreamer1.0-libav ffmpeg libegl1 libopengl0 libxcb-cursor0
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
cd client && ../.venv/bin/python -m encore_client --demo
```

`--demo` starts a built-in fake server that replays recorded events, so the timeline, Highlights and saved clips work without a camera or a model. Click **Open video**, then **Start session**.

**Share a highlight to Instagram or Twitch.** In **Saved clips**, select a clip and choose **Share…**. The app saves the edited camera clip as an MP4 and opens the platform in your browser to finish posting. [Instagram and Twitch sharing](client/README.md#share-a-saved-clip-to-instagram-or-twitch)

**Upload a highlight to YouTube.** Use the team's configured `encore-moment-youtube.zip` release asset. In **Saved clips**, choose **Upload to YouTube…**, connect your channel and confirm the title and visibility (initially **Private**). The desktop sends the selected camera clip and room audio directly from your PC. The bounds match the clip preview. [Account connection and release setup](client/README.md#upload-a-saved-clip-to-youtube)

**With real detection** (model folders from the Kaggle outputs: [setup](docs/app-versions.md#the-model-files)):

```bash
# V2 · on-device: nothing leaves the computer
PYTHONPATH=client .venv/bin/python -m encore_client --no-player --mic --profile v2 \
  --models "$PWD/models-device" --face-python "$PWD/.venv-face/bin/python"

# V1 · AWS GPU: deploy once and keep the SSM port forward running (deploy/aws-v1/README.md), then connect
PYTHONPATH=client .venv/bin/python -m encore_client --profile v1 --no-player --mic --server ws://127.0.0.1:8765

# Both: a V1 · Server | V2 · On-device switch at the top of the window picks the version of the next session
PYTHONPATH=client .venv/bin/python -m encore_client --profile v1 --no-player --mic --server ws://127.0.0.1:8765 \
  --models "$PWD/models-device" --face-python "$PWD/.venv-face/bin/python"
```

Enable the camera in the app for face inference and clip recording. The V1 server has no login of its own: the GPU instance has no inbound ports, so reach it only through SSM port forwarding and never expose its port.

<details>
<summary>Windows, headless and bench options</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
cd client
..\.venv\Scripts\python -m encore_client --demo --no-player
```

- Headless delivery check: `python -m encore_client --demo --headless` (from `client/`)
- Test video: `bash client/tools/make_test_video.sh client/samples/test-movie.mp4 30`
- Live model scores from your microphone: `scripts/encore-bench` ([client/README.md](client/README.md))
- Smaller V1 upload: add `--webp-quality 80` or `75`

</details>

---

## 📁 Code Map

```text
client/encore_client/
  sensing/        camera.py, live_mic.py, linear_aec.py, aec_mode.py     camera, microphone, echo cancellation
  session/        session.py, device.py, ws.py, journal.py               session delivery, V2 queue, V1 WebSocket, SQLite log
  clips/          capture.py, recorder.py, export.py, download.py        rolling buffer, WebM, MP4 export
  player/         GStreamer content player and playback anchors
  ui/             workspace, Highlights, clip review and trimming
  bench/          test bench with live model scores
server/encore_server/
  server.py, stream.py, session.py      WebSocket session, replay cursor
  profiles.py                           V1 (`server`) and V2 (`device`) model sets
  score_queue.py                        Redis Streams scoring jobs for the V1 GPU worker
  ast_worker.py, face_worker.py         V1 sound worker (GPU, or int8 on a CPU) and face worker
  audio.py, vision.py, fusion.py        sound and face scoring, reaction rules
  detector.py, history.py               events, PostgreSQL history (Amazon RDS on AWS)
server/tools/kaggle/                    training notebooks 1–6
server/tools/model_folder.py            assembles a model folder and checks SHA-256
server/tools/ast_int8.py                exports the int8 AST and compares it with fp32
contracts/                              message schema, fixtures, clip-window rules
deploy/aws-v1/                          AWS stack, rollout over SSM, RDS check
deploy/                                 Docker Compose, Kubernetes, smoke test
docs/                                   studies, acceptance record, diagrams
documents/                              course submission sources and PDFs
client/tab-demo/                        Chrome tab prototype (labelled prototype, not the product)
```

---

## 📑 Documentation

| Topic | Document |
|---|---|
| Runtime data flow and model sources | [docs/desktop-runtime.md](docs/desktop-runtime.md) |
| V1/V2 profiles, reaction rules and levels | [docs/app-versions.md](docs/app-versions.md) |
| V1 on AWS (EC2, K3s, Redis Streams, RDS) | [deploy/aws-v1/README.md](deploy/aws-v1/README.md) |
| Audio model study and fine-tuning | [docs/em-11-model-comparison.md](docs/em-11-model-comparison.md) |
| Face model study | [docs/face-models.md](docs/face-models.md) |
| Echo cancellation | [docs/em-10-aec-evaluation.md](docs/em-10-aec-evaluation.md) |
| Upload size and image quality | [docs/v1-upload-quality.md](docs/v1-upload-quality.md) |
| Architecture guide (Korean) | [docs/diagrams/architecture-guide.ko.md](docs/diagrams/architecture-guide.ko.md) · [December 1 draw.io diagrams](docs/diagrams/encore-moment.drawio) |
| Requirement acceptance (R1–R11) | [docs/em-28-acceptance.md](docs/em-28-acceptance.md) |
| Message contract and clip rules | [contracts/README.md](contracts/README.md) |
| Docker Compose, Kubernetes and server history | [deploy/README.md](deploy/README.md) |
| Course submissions | [Architecture and implementation (C/D)](documents/encore_moment_submission_cd.pdf) · [Earlier submissions](documents/README.md) |
| Project blog | [Encore Moment on Notion](https://app.notion.com/p/LG-Encore-Moment-427f3ee262f481d0a12dca4850f76097) |

---

## 👨🏻‍💻 Team

| Name | Role | Email |
|---|---|---|
| Chul Park | Media buffering, transport, deployment, integration | [parkchul1@hanyang.ac.kr](mailto:parkchul1@hanyang.ac.kr) |
| Pavel Kim | Server sessions, event records, result stream | [skydish@hanyang.ac.kr](mailto:skydish@hanyang.ac.kr) |
| Soyeon Seol | UI, Highlights, clip review | [ssy050915@hanyang.ac.kr](mailto:ssy050915@hanyang.ac.kr) |
| Yujeong Heo | Echo cancellation, audio inference, intensity evaluation | [gjdbwjd03@hanyang.ac.kr](mailto:gjdbwjd03@hanyang.ac.kr) |

All members: Department of Information Systems, Hanyang University.

[![Encore Moment’s one-week sprint from Jira planning through GitHub review, with the team's Slack channels, developer workstations and Tailscale access to AWS EC2.](docs/images/team-workflow.webp)](docs/images/team-workflow.webp)

One-week sprints planned in **Jira**, discussed in **Slack**, merged through **GitHub** pull requests reviewed by a teammate with CI passing. Compute: Kaggle for training, AWS for V1 GPU inference and event history (RunPod for the first GPU tests), an AWS EC2 development host over Tailscale. Documentation in English; discussion and reviews in Korean.

<details>
<summary>Original Submission B design</summary>

![Submission B architecture: the PC sends microphone audio and sampled camera frames to a Kubernetes inference service, which signals the PC to save a local clip.](docs/images/system-architecture.svg)

| Submission B | Final |
|---|---|
| FastAPI → Redis Streams → inference worker | `asyncio` + `websockets` session server → Redis Streams → GPU inference worker (V1 on AWS) |
| Published YAMNet + MediaPipe on the server | Fine-tuned AST + ConvNeXt on a GPU (V1); fine-tuned YAMNet + MediaPipe heads on the PC (V2) |
| Laughter, scream, gasp | + cheering, applause |
| Docker Compose on EC2, then Kubernetes | K3s on one EC2 GPU instance with Amazon RDS (first tested on RunPod); Compose and Kubernetes configurations in `deploy/` |
| Raw media upload | WebP + Opus (−82% vs JPEG + PCM), or none (V2) |

</details>


<p align="center">CSE406 Software Engineering · Group Encore · Hanyang University · with LG Electronics</p>
