# Encore Moment

<img src="docs/images/encore-moment-banner.webp" width="100%" alt="Encore Moment. Too late to hit record? Got the last 15s. An opera patron calls for an encore.">

A laugh on the couch is usually over by the time someone reaches for a phone. Encore Moment uses the room’s camera and microphone to save that reaction, including the 15 seconds leading up to detection.

Two questions shaped the design. How can we tell a laugh in the room from one on the soundtrack? And how little audio and video can we send to a server and still catch the reaction? We built two versions on PC to explore those questions. One sends small samples to a server. The other runs entirely on the viewer’s PC. We’d like to bring the same experience to LG smart TVs and CLOiD.

<a id="what-it-does"></a>

## 💁🏻‍♂️ What It Does

Encore Moment uses the room microphone and audience camera to capture how people react while watching together. When someone **laughs, screams, gasps, cheers, or applauds**, it saves the room from **15 seconds before** the reaction to **10 seconds after** it, for review in **Tonight's Highlights**.

<p align="center"><a href="#quick-start">Quick start</a> · <a href="#architecture">Architecture</a> · <a href="#tradeoffs">V1 vs V2</a></p>

### Why we built it

<p align="center">
  <a href="https://giphy.com/gifs/OnceInHollywood-leonardo-dicaprio-leo-kd9BlRovbPOykLBMqX"><img src="https://media.giphy.com/media/kd9BlRovbPOykLBMqX/giphy.gif" width="160" alt="Leonardo DiCaprio leans forward in his chair and points at the TV."></a><br>
  <em>By the time you hit record, the moment’s already over.</em>
</p>

When a film plays through our desktop player, its soundtrack gives the echo canceller a reference for cleaning up the microphone signal. We can then run larger models on the server using small analysis samples, or use lighter models on the PC and keep all sensing data local. In both versions the PC records the clip at its own quality. [Device tests](#on-device) · [Traffic measurements](#traffic)

---

<a id="architecture"></a>

## ⚙️ Architecture

### V1 · Server-assisted

![V1 architecture. The PC sends Opus audio and WebP frames through a private WebSocket tunnel to the AWS session server. It receives reaction events and saves clips from its local recording.](docs/images/architecture-v1-runtime.png)

The client samples a 320×180 frame and 16 kHz mono audio for analysis. The API pod sends scoring jobs through Redis Streams to one inference worker. YuNet locates faces on the CPU. The AWS worker requests CUDA for AST audio inference and ConvNeXt face classification. The session server combines scores and returns event updates to the PC.

### V2 · On-device

![V2 on-device architecture. The desktop feeds raw samples to the CPU detector through a two-chunk queue. Reaction events select footage from the local recording.](docs/images/architecture-v2-runtime.png)

Each microphone chunk goes directly into a queue in the desktop app, paired with a 320×180 RGB frame when one is available. The queue holds up to two pending chunks. If it fills, the newest chunk replaces the oldest waiting one. A background worker runs YAMNet on the PCM audio, uses a MediaPipe helper process for faces, and returns reaction events to the app. V1 and V2 share the event format and decision logic, with thresholds tuned for each model set.

**How an event becomes a clip.** **OPEN** protects footage from 15 s before the trigger. **UPDATE** (a repeat detection of the same event) moves the end to 10 s after that detection, and clips that overlap are merged into one. **FINAL** marks the end of detection, and the PC writes the WebM once the post-event footage exists. Example: first trigger at 1:40 → 1:25–1:50; a re-trigger at 1:44 → 1:25–1:54. A clip is at most 1:30 and at least 0:15. A longer reaction continues in a linked part that starts exactly where the previous one ends, so no footage is saved twice; the cut moves earlier if needed so that part is at least 15 s long (a clip from 0:00 re-triggered at 1:25 becomes 0:00–1:20 and 1:20–1:35). Each saved file also keeps 5 s of hidden footage at both ends, so its borders can be widened by up to 5 s when the clip is reviewed.

| Where | Store | Contents |
|---|---|---|
| Viewer's PC | WebM files + JSON clip index | The clips and their status |
| Viewer's PC | `sessions.sqlite3` (`session_log`) | Session, controls, every event revision (OPEN, UPDATE, FINAL) |
| V1 server | SQLite outbox → Amazon RDS PostgreSQL `reaction_events` | One row per finalized event. **No audience media** |

**Where V1 runs.** One CloudFormation stack in Seoul (`ap-northeast-2`) holds a `g4dn.xlarge` GPU instance running K3s, a private RDS PostgreSQL instance, Secrets Manager passwords and a private S3 bucket for releases. The instance accepts no inbound traffic: deployment and the laptop's connection both go through AWS Systems Manager (SSM). Inside K3s the session server keeps session order, fusion and FINAL commits, and hands each scoring job to a GPU worker through Redis Streams. [AWS deployment guide](deploy/aws-v1/README.md)

[Architecture guide (Korean)](docs/diagrams/architecture-guide.ko.md) · [Deployment](docs/diagrams/deployment.png) · [Earlier draw.io diagrams](docs/diagrams/encore-moment.drawio) · [Message contract](contracts/README.md)

---

<a id="fine-tuning"></a>

## 🧠 What Fine-tuning Bought Us

We started from the off-the-shelf models in the Submission B design: published **YAMNet** for sound and **MediaPipe's smile score** for faces. They found fewer than half of the laughs, and the original server did not listen for cheering or applause, although YAMNet scores both and finds about half of those clips. We trained four models in **Kaggle Notebooks** on public datasets, then measured each on clips and people kept out of training, the way the server sees them.

| Version · input | Training data | What we trained | Kaggle notebook |
|---|---|---|---|
| V1 · sound | FSD50K, extra Freesound gasps, VocalSound negatives, Zeroth-Korean speech behind clips | LoRA (rank 6) on AST query/value in all 12 layers + new 6-way head: **225,798 trainable numbers, ~1 MB file** | 4 · [`em11-ast-finetune`](server/tools/kaggle/em11-ast-finetune.ipynb) |
| V1 · face | FER2013 + FER+ labels, CelebA, RAVDESS, GRID | ConvNeXt-Tiny on YuNet-aligned 112 px faces, every layer | 5 · [`em-face-convnext`](server/tools/kaggle/em-face-convnext.ipynb) |
| V2 · sound | FSD50K development set | Output layer on frozen YAMNet embeddings, 14 epochs | 3 · [`em11-finetune`](server/tools/kaggle/em11-finetune.ipynb) |
| V2 · face | Same face data and splits | 52 blendshapes + 3 head-pose values → 55·32·2 network, **1,858 weights** | 6 · [`em-face-mediapipe`](server/tools/kaggle/em-face-mediapipe.ipynb) |

### Sound: reactions found on evaluation clips (strong sound alone)

| Reaction | Off-the-shelf YAMNet | **V1 · AST + LoRA** | **V2 · YAMNet + head** |
|---|---|---|---|
| Laughter (236 clips) | 104 (44%) | **170 (72%)** | 135 (57%) |
| Scream (113) | 78 (69%) | **84 (74%)** | 74 (65%) |
| Gasp (43) | 22 (51%) | **32 (74%)** | 27 (63%) |
| Cheering (85) | 44 (52%)\* | **74 (87%)** | 54 (64%) |
| Applause (100) | 58 (58%)\* | **81 (81%)** | 69 (69%) |
| **All five (577)** | **306 (53.0%)** | **441 (76.4%)** | **359 (62.2%)** |

\* The original server was not set up for cheering or applause, but published YAMNet scores both. These two cells use levels chosen on the dev clips with the study's rule ([EM-11](docs/em-11-model-comparison.md), section 6); V1 and V2 use the app's own rule for these two ([rules](docs/app-versions.md)), so these rows compare only roughly. On laughter, scream and gasp all three models work at the same false-event budget: 204 of 392 clips (52.0%) for the baseline, 286 (73.0%) for V1, 236 (60.2%) for V2.

- **V1 finds 23.4 points more** (53.0% → 76.4%), and the laughter gain is significant (44% → 72%, p < .0001). At the baseline's false-event budget it opens fewer false screams and gasps (113 → 37, 215 → 100) but slightly more false laughs (98 → 104). Ranking quality (AP) rose most where the baseline was weakest: gasp .223 → .611, laughter .633 → .840.
- **V2 gains 9.2 points** (53.0% → 62.2%) with the same network, the same input and the same 6 ms per window as the published model. The laughter gain is significant (44% → 57%, p < .0001); it finds 4 fewer screams (not significant). At the baseline's false-event budget it also opens **fewer false events** than the baseline on all three original reactions (laughter 98 → 74, scream 113 → 55, gasp 215 → 175).

### Face: smiles found vs. false opens (people never seen in training)

| Model | Laughing faces found (of 256) | False opens (of 2,304) |
|---|---|---|
| Off-the-shelf MediaPipe smile | 175 (68%) | 647 (28%) |
| **V1 · ConvNeXt-Tiny** | **231 (90%)** | 426 (18%) |
| **V2 · MediaPipe + head** | 139 (54%) | **239 (10%)** |

Both face models cut false opens (−34% and −63%). V1 also finds more, including faces far from the camera, where MediaPipe finds a face in only 1% of frames. V2 finds fewer, which is acceptable because **a face never opens a reaction on its own**; it only lets a weaker sound count, so a wrong face is the more expensive error.

[Audio study (EM-11)](docs/em-11-model-comparison.md) · [Face study](docs/face-models.md) · [Rules and thresholds](docs/app-versions.md)

---

<a id="traffic"></a>

## 🗜️ Traffic: What Compression Saves

The detector needs only what a person would need to judge a reaction: a small frame every 0.5 s and mono speech-band audio. Everything else stays on the PC. We measured the same 12-second input (a fixed portrait and a recorded laugh) through the real client and server with each payload:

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

- **WebP + Opus is 82.1% smaller than JPEG + PCM** and 97.9% smaller than raw. All three V1 runs delivered the same laughter event (OPEN → UPDATE → FINAL) with zero dropped audio chunks.
- **What it cost:** the face detector found a face in 18 of 23 windows instead of 23. That is why Q87 is the default and Q80/Q75 are opt-in: the smaller files are measured, but their effect on expression accuracy is not.
- Codecs are negotiated independently, so a peer without WebP or Opus falls back to JPEG/RGB or PCM instead of failing.
- Per-hour figures scale the fixed-portrait test; a moving scene measured 124,976 B per 12 s at Q87 (≈37 MB/h). Byte totals are WebSocket payloads only (no TCP/TLS framing or control messages). [Upload study](docs/v1-upload-quality.md)

---

<a id="on-device"></a>

## 📺 Why V2 Must Fit LG Hardware

The goal is to run the same flow where people actually watch together: an **LG smart TV**, the **CLOiD home robot**, or an **LG gram** laptop. None of them has a datacenter GPU.

| Target | Processor (public information) | What it means for us |
|---|---|---|
| LG OLED evo 2026 (C6, G6, W6) | **α11 AI Processor 4K Gen3**, an LG SoC with a "Dual AI Engine"; LG reports a 5.6× NPU gain over the 2025 α9 Gen8 | LG uses that NPU for picture and sound processing, so a third-party detector should plan on the Arm CPU budget left beside webOS |
| Earlier LG OLED (2024) | α9 family on a **quad-core Arm Cortex-A78 CPU + Mali-G510 GPU** (Arm) | A realistic floor for installed TVs: four mobile-class cores, no CUDA |
| LG CLOiD (CES 2026) | An LG **chipset integrated into the head** that acts as the robot's brain; LG has not published its model or specifications | Shared with LG's own vision-language and vision-language-action models, so a reaction detector must be a small guest |
| LG gram | Laptop x86 CPU | Same as our test PC |

That is why V2 uses **small models** and V1 does not try to run on a device:

| | V1 · server models | V2 · on-device models |
|---|---|---|
| Sound | AST: ≈85 M params. **141 ms per window on 2 CPU threads** (needs a GPU: 11 ms on a T4) | YAMNet: **3.7 M params, 6.1 ms per window on 2 CPU threads** (23× faster) |
| Face | YuNet + ConvNeXt-Tiny: `convnext.onnx` ≈110 MB, 24–71 ms on 2 CPU threads | MediaPipe Face Landmarker + a **1,858-weight** head (a few dozen KB) |
| Budget per 0.48 s window | Too heavy for a shared TV CPU | Fits with room to spare on a desktop CPU |

**AST in int8 on a CPU (2026-12-03, not yet validated on our clips).** With `--ast-device cpu-int8` the V1 sound model runs from `ast-int8.onnx`: the same merged AST, its linear layers quantized to int8 with ONNX Runtime ([`server/tools/ast_int8.py`](server/tools/ast_int8.py)). On 2 threads of an x86 cloud CPU the worker answered a window in **27.5 ms instead of 103.5 ms (3.8× faster)**, and the file shrank from 341 MB to 87 MB. These timings used the AST's architecture with **random weights**, because our weights live on the team server; speed does not depend on the weights, but accuracy does. Scores moved by at most 0.027 on those weights. Before int8 replaces fp32 anywhere, `ast_int8.py compare` must show on our evaluation clips that no event changes at the server levels. If it holds, V1's sound recall (76.4%) no longer needs a GPU: about 6% of two CPU threads per 0.48 s hop.

**V1 face model on the GPU (2026-12-03).** V1 had installed the CPU build of ONNX Runtime, so ConvNeXt ran on two CPU threads even on a GPU host; that is the likely cause of the 46.2 ms face time against 13.5 ms for sound measured on RunPod (below). The image now installs `onnxruntime-gpu` with its CUDA and cuDNN wheels ([`server/requirements-face-convnext-gpu.txt`](server/requirements-face-convnext-gpu.txt)), the face worker logs the provider it got, and with `ENCORE_REQUIRE_GPU=1` it refuses to start on the CPU. The new face time on AWS is still to be measured.

**What we measured and what we did not.** The December 1 V2 build ran end-to-end over loopback on a PC CPU at 10 and 25 fps (faces in 87/87 windows, zero dropped audio). We have **not** run it on a TV or on CLOiD. YAMNet is a MobileNet that ports routinely to mobile NPUs, and both team heads are tiny, so V2 is the version we would port first; the port itself is future work.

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

**The trade in one sentence:** V2 gives up about **14 points of sound recall and 36 points of face recall**, and in return sends **zero bytes**, needs **no GPU**, works **offline**, and opens **44% fewer false face matches**. Both versions still find more than the off-the-shelf baseline (53.0% sound recall). We kept both because they answer different deployments: V1 where a home has bandwidth and the service runs a GPU, V2 where the device is the product.

---

<a id="decisions"></a>

## 🧭 Decisions We Argued About

Each row was a real fork in the project. The linked documents keep the measurements that decided it, including the ones that went against us.

| Question | What we tried | What we chose, and why |
|---|---|---|
| Server or device? | One server design (Submission B) | **Both share the same reaction rules and event format.** Choose `--profile v1` for the remote GPU or `--profile v2` for local CPU inference. The desktop records the clips in either mode. |
| Fine-tune all of YAMNet or only its head? | `yamnet-full` and `yamnet-head` | **Head only.** Full fine-tuning found more laughs (65%) but opened *more* false laughs (132 vs 98) and screams (189 vs 113). The head was the only variant that beat the baseline on both recall and false events |
| Is AST worth it? | AST as published lost much of its advantage on our 0.975 s windows (gasp AP .341 vs .482 on whole clips) | **LoRA on the short window**, plus Freesound gasps and Korean speech behind clips. Our **first run failed** our own bar (fewer screams, p = .009) because thresholds came from one fold with 12 gasp clips. We traced it, trained four more fold models so that each of the 2,790 dev clips was scored by a model that never saw it, and chose thresholds on all of them. The second run passed except one condition (104 vs 98 false laughs), which we accepted and recorded |
| Which face model? | ConvNeXt-Tiny, a network on MediaPipe values | **Neither passed the bar we set before running them.** We use them because they open wrongly far less than MediaPipe's smile, and we restricted faces to *supporting* a sound, never opening one |
| How small can the upload be? | RGB → JPEG → WebP + Opus, Q87/Q80/Q75 | **WebP Q87 + Opus 24 kbps by default.** Q75 saves another 31% but its effect on expression accuracy is unmeasured, so it stays opt-in |
| Where do clips live? | Server-side storage in early drafts | **Only on the PC.** The server returns timestamps, not media. Its history in Amazon RDS stores FINAL metadata only |
| How do we avoid fooling ourselves? | — | Thresholds chosen on dev clips and validation people only. Where evaluation clips were looked at, the report says so. Licences (FSD50K partly, CelebA, RAVDESS: non-commercial) are flagged before any use outside the course |

---

<a id="runtime-verification"></a>

## ✅ Verification

The V1 figures below were measured on our earlier GPU host, a RunPod Pod with an RTX 4000 Ada, before V1 moved to AWS. They will be replaced with measurements from the AWS deployment.

| Area | Result |
|---|---|
| V1 · RunPod (earlier GPU host) | Team AST LoRA and ConvNeXt weights passed checksum checks on an RTX 4000 Ada. `/livez` and `/readyz` returned HTTP 200. A recorded laugh produced OPEN → UPDATE → FINAL inside the Pod; reconnect replay returned one final event. Median server inference at Q87: sound 13.5 ms, face 46.2 ms |
| V2 · December 1 loopback build | Both team weights and Face Landmarker matched their SHA-256. At 10 and 25 fps each 30-second run had faces in 87/87 windows, zero dropped audio, three SQLite revisions, and a ready WebM that decoded |
| Storage | PostgreSQL 18.6 held one FINAL row whose JSON exactly matched the PC's SQLite FINAL |
| Tests | 383 client tests passed, 2 skipped. CI: `Client integration` and `Server deployment smoke` on Ubuntu |

**Known limits.** Sound and face were evaluated separately, not together on a real audience. The figures above for V1 come from RunPod, not yet from the AWS deployment. V2 has not been ported to LG hardware. Per-requirement status: [R1–R11 acceptance record](docs/em-28-acceptance.md).

<details>
<summary>Evidence for each runtime path</summary>

| Path | Evidence | Remaining demonstration |
|---|---|---|
| V1 remote inference (RunPod) | On an RTX 4000 Ada, the team's AST LoRA and ConvNeXt weights passed checksum checks. Both health probes returned HTTP 200. A fixed face and recorded laugh sent over the Pod's loopback WebSocket produced OPEN, UPDATE and FINAL. Reconnect replay returned one final event. | Repeat on the AWS deployment from the presentation laptop through SSM and reopen the resulting local WebM. Ubuntu recorder tests already saved and decoded WebMs for raw and MJPEG camera inputs. |
| V2 · December 4 in-process queue | With socket connections and listeners disabled, the trained CPU models processed 50 chunks of recorded audio paired with a fixed face. A laughter event reached OPEN, UPDATE and FINAL with zero dropped audio chunks. | Test with a live webcam and microphone on the target PC. |
| V2 · December 1 loopback build | Both Kaggle exports and the public Face Landmarker matched the expected hashes. At both 10 and 25 fps, a fixed face and recorded laugh produced one ready VP8/Opus WebM covering a full 30 s, three SQLite revisions, face detection in 87/87 windows and zero audio drops. A separate 1 s camera outage remained visible after the cadence fix. | Verify the presentation webcam and microphone. GStreamer decoded both tracks. The FFmpeg 8.0.1 end-of-file Opus warning also appeared on a control WebM. See the [test results and Kaggle sources](docs/diagrams/architecture-guide.ko.md#v2-실모델로-로컬-클립-저장-확인--2026-12-01). |
| PC storage | Both profiles save WebM files with a JSON clip index and journal accepted revisions in desktop SQLite. One event produced OPEN, UPDATE and FINAL at cursors 1, 2 and 3. | The desktop journal is in main through [PR #88](https://github.com/SWE-encore/encoremoment/pull/88). `--log PATH` also records a JSON Lines trace. |
| Server storage | With history enabled, a SQLite outbox retries FINAL delivery to PostgreSQL. In a storage test using a deterministic audio detector and an isolated PostgreSQL 18.6 instance, `reaction_events` contained one FINAL row whose JSON exactly matched the desktop SQLite FINAL. | On AWS, history is on: each rollout's smoke test reads its FINAL back from RDS over verified TLS (`deploy/aws-v1/verify.py`). |
| Deployment | The RunPod service used three Python environments and a 50 GB volume. V1 now deploys to AWS with CloudFormation, K3s, Redis Streams and RDS ([PR #93](https://github.com/SWE-encore/encoremoment/pull/93)). | Record the AWS rollout's health probes, inference times and RDS FINAL here. |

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

**With real detection** (model folders from the Kaggle outputs: [setup](docs/app-versions.md)):

```bash
# V2 · on-device: nothing leaves the computer
PYTHONPATH=client .venv/bin/python -m encore_client --no-player --mic --profile v2 \
  --models "$PWD/models-device" --face-python "$PWD/.venv-face/bin/python"

# V1 · AWS GPU: deploy once (deploy/aws-v1/README.md), forward the server's port, then connect
#   (keep the port forward from "Connect the desktop app" in deploy/aws-v1/README.md running)
PYTHONPATH=client .venv/bin/python -m encore_client --profile v1 --no-player --mic --server ws://127.0.0.1:8765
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
  ast_worker.py, face_worker.py         V1 GPU sound worker (or int8 on a CPU) and face worker
  audio.py, vision.py, fusion.py        sound and face scoring, EM-11 rules
  detector.py, history.py               events, PostgreSQL history (Amazon RDS on AWS)
server/tools/kaggle/                    training notebooks 1–6
server/tools/model_folder.py            assembles a model folder and checks SHA-256
server/tools/ast_int8.py                exports the int8 AST and compares it with fp32
contracts/                              message schema, fixtures, clip-window reference rules
server/encore_server/score_queue.py     Redis Streams scoring jobs for the V1 GPU worker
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
| V1/V2 profiles and thresholds | [docs/app-versions.md](docs/app-versions.md) |
| V1 on AWS (EC2, K3s, Redis Streams, RDS) | [deploy/aws-v1/README.md](deploy/aws-v1/README.md) |
| Audio model study and fine-tuning | [docs/em-11-model-comparison.md](docs/em-11-model-comparison.md) |
| Face model study | [docs/face-models.md](docs/face-models.md) |
| Upload size and image quality | [docs/v1-upload-quality.md](docs/v1-upload-quality.md) |
| Architecture diagrams (Korean) | [docs/diagrams/architecture-guide.ko.md](docs/diagrams/architecture-guide.ko.md) |
| Requirement acceptance (R1–R11) | [docs/em-28-acceptance.md](docs/em-28-acceptance.md) |
| Message contract | [contracts/README.md](contracts/README.md) |
| Deployment and server history | [deploy/README.md](deploy/README.md) |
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
