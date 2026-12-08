# The two versions of the app

Both versions use the same reaction detector and event format. The desktop selects the runtime with
`--profile v1` (remote WebSocket) or `--profile v2` (in-process queue), or offers both behind a switch in the window
([switching](#switching-between-v1-and-v2-in-the-app)). The model sets and thresholds are defined in `server/encore_server/profiles.py`.

| | `server` | `device` |
|---|---|---|
| Runs on | a GPU host; the PC connects to it | the user's own computer, CPU only |
| Sound | AST fine-tuned with LoRA ([EM-11](em-11-model-comparison.md), section 8) | YAMNet with a fine-tuned head (section 7) |
| Faces | YuNet finds them, fine-tuned ConvNeXt-Tiny scores them ([face models](face-models.md)) | MediaPipe Face Landmarker, a fine-tuned network on its numbers |

Without `--profile` the server runs as before: the published YAMNet, MediaPipe's smile score and `detector-v3`'s
levels for laughter, scream and gasp.

## Reactions and rules

The reactions are **laughter, scream, gasp, cheering and applause**. Shout, sigh and crying are not detected.

Each reaction has its own rule. It opens

- on **strong sound** alone, or
- on **weaker sound together with its face score**, inside five seconds: three full hops (0.48 s each) of both for
  laughter, cheering and applause, one for scream and gasp, which are over within a second.

The face score is `laugh` (a smile or a laugh) for laughter, cheering and applause, and `startled` (surprised or
scared) for scream and gasp. The strongest of up to four faces counts. A face never opens a reaction alone and never
decides which one it is. Without a face model, or with the camera off, only strong sound opens.

| Reaction | Face | `server`: strong / with face | `device`: strong / with face |
|---|---|---|---|
| laughter | `laugh` | 0.85 / 0.6 | 0.85 / 0.8 |
| scream | `startled` | 0.7 / 0.35 | 0.85 / 0.7 |
| gasp | `startled` | 0.7 / 0.5 | 0.6 / 0.4 |
| cheering | `laugh` | 0.7 / 0.45 | 0.7 / 0.5 |
| applause | `laugh` | 0.925 / 0.85 | 0.9 / 0.8 |
| Face level | | `laugh` 0.42, `startled` 0.5 | `laugh` 0.795, `startled` 0.51 |

## How the levels were chosen

Never on the eval clips or the test people. Sound: FSD50K's dev clips, each scored by a model that never trained on it.
Faces: the validation people.

- **Strong, laughter, scream and gasp:** the level that finds most dev clips while the false opens stay within those of
  `detector-v3` (EM-11, section 7).
- **Strong, cheering and applause:** at most 10 % of every other group of dev clips, at most 55 false opens (today's
  laughter), and at most 1 % of the dev everyday clips. Cheering and applause are not false for each other. *The 1 % was
  added after the eval clips had shown applause opening on 392 of 8,281 everyday clips; the levels themselves come from
  the dev clips.*
- **With a face:** the lowest level with at most 2.25 times the false opens of the strong one on dev. If one face in five
  supports wrongly, a face then adds at most a quarter. That is an assumption, not a measurement.
- **`laugh`:** the lowest level with no more wrong faces among the validation people than MediaPipe's smile has at 0.20, and at
  half the level (where an event is kept open) no more than at 0.10. *This rule was thought of after the test results
  had been seen; the level uses none of the test people.* **`startled`:** the lowest level that at most 10 % of the other
  validation clips reach.

## What they find

Eval clips, clean. *Found* and *other clips* (clips of any other group, everyday ones included, that reach the level;
cheering and applause do not count against each other) are counted per clip, not replayed. The first number is strong sound alone. The second is weaker sound, as if the right face were always there: an
upper limit for both.

| Reaction | `server` found | `server` other clips | `device` found | `device` other clips |
|---|---|---|---|---|
| laughter (236) | 170 → 188 | 92 → 159 | 135 → 144 | 69 → 100 |
| scream (113) | 84 → 97 | 52 → 134 | 74 → 94 | 69 → 147 |
| gasp (43) | 32 → 35 | 90 → 195 | 27 → 34 | 164 → 411 |
| cheering (85) | 74 → 82 | 67 → 155 | 54 → 65 | 71 → 152 |
| applause (100) | 81 → 87 | 86 → 145 | 69 → 76 | 77 → 166 |

Today's server finds 104 laughter, 78 scream and 22 gasp clips. It is not set up for cheering or applause, but
published YAMNet scores both: at levels chosen on the dev clips with EM-11's rule (section 6) it finds 44 cheering and 58
applause clips.

Faces, at these levels (the four conditions together; clips of people that no model trained on):

| | Found | Opened wrongly | Opened wrongly, validation |
|---|---|---|---|
| ConvNeXt `laugh` 0.42 | 231/256 | 426/2304 (18 %) | 216/1152 (19 %) |
| Network `laugh` 0.795 | 139/256 | 239/2304 (10 %) | 180/1152 (16 %) |
| MediaPipe's smile 0.20 (today) | 175/256 | 647/2304 (28 %) | 388/1152 (34 %) |
| ConvNeXt `startled` 0.5 | 411/512 | 440/2048 (21 %) | 102/1024 (10 %) |
| Network `startled` 0.51 | 211/512 | 296/2048 (14 %) | 101/1024 (10 %) |

## Limits

This evaluation records the original Kaggle study. For the subsequent GPU test on RunPod (V1 has since moved to AWS), its 12-second paired audio/face input, and the verification still needed on the presentation PC, see the [runtime checks](../README.md#runtime-verification).

- **Neither face model passed the bar** set before the runs (significantly more laugh clips than today's smile at a
  comparable level). They are used because they open wrongly less often; that was the team's choice.
- `startled` opens wrongly twice as often (ConvNeXt) on the test people as on the validation people. The other acted
  emotions are what it opens on, not talking or laughing.
- Face and sound together were never measured, only each on its own. No recording of a real audience was used.
- The levels with a face rest on the one-in-five assumption above.
- The numbers count clips, so a clip of several events counts once. The one hop that is enough for scream and gasp was
  set with the rules, not measured.
- MediaPipe hardly finds a face far from the camera (1 % of the frames in the `far` condition), YuNet finds it in all.
- These timings come from Kaggle, before the GPU test on RunPod. On Kaggle's T4, AST
  took 11 ms per window (there is one every 480 ms) and ConvNeXt 10 ms per frame. On two CPU threads AST needs 129 to
  141 ms, YuNet and ConvNeXt 24 ms with one face and 71 ms with four.
- Licences: FSD50K (some clips non-commercial), CelebA and RAVDESS (non-commercial) are not settled for use outside the
  team.

## The model files

They are not in the repository. `server/tools/model_folder.py` puts a profile's folder together: it downloads the
published files at pinned versions, takes the fine-tuned ones from the notebooks' outputs, and checks every SHA-256.
The profile loader checks them again at each start.

| Profile | File | From |
|---|---|---|
| `server` | `ast/` (config, preprocessor config, weights) | Hugging Face, `MIT/ast-finetuned-audioset-10-10-0.4593` |
| | `ast-lora.safetensors` | notebook 4, `models/` (the run with five models) |
| | `yunet.onnx` | OpenCV Zoo |
| | `convnext.onnx` | notebook 5, `models/` |
| `device` | `yamnet-head/` | notebook 3, `export/yamnet-head.tar.gz` |
| | `face_landmarker.task` | Google |
| | `mediapipe-head.json` | notebook 6, `models/` |

```sh
.venv-server/bin/python server/tools/model_folder.py server models-server --from NOTEBOOK4 --from NOTEBOOK5
.venv-server/bin/python server/tools/model_folder.py device models-device --from NOTEBOOK3 --from NOTEBOOK6
```

## Running the device version

Run the desktop app with Python 3.12 and the assembled `models-device` folder. Install the client and `server/requirements-yamnet.txt` in the app environment and `deploy/models/requirements-face.txt` in the face helper’s environment. [Client setup](../client/README.md) · [Model dependencies](../deploy/models/README.md)

```sh
PYTHONPATH=client .venv/bin/python -m encore_client --profile v2 --no-player --mic \
  --models "$PWD/models-device" --face-python "$PWD/.venv-face/bin/python"
```

The session queues raw PCM and optional RGB frames for a local inference worker. Leave out `--face-python` for sound only. Existing commands using `--local-server device` select the same runtime.

For tools that need a WebSocket endpoint, start the device models as a separate service and connect the tool to its URL.

```sh
PYTHONPATH=server .venv-server/bin/python -m encore_server --profile device --models models-device \
  --face-python "$PWD/.venv-face/bin/python"
```

## Switching between V1 and V2 in the app

Give the app both a V1 server and the V2 model folder. `--profile` picks the version selected at launch, and V1 is the default:

```sh
PYTHONPATH=client .venv/bin/python -m encore_client --profile v1 --no-player --mic --server ws://127.0.0.1:8765 \
  --models "$PWD/models-device" --face-python "$PWD/.venv-face/bin/python"
```

The header shows **V1 · Server | V2 · On-device**. Click one and the next **Start session** (or **New session** after
End) uses it, with nothing to restart.

- **During a session:** the switch shows the version in use and is locked until End. A new version means a new session,
  with its own ID and highlights.
- **Each button says if its version can run.** V1 shows **Checking…**, **Server** or **Unavailable**. The app asks
  the server's `/readyz` every 3 seconds while no session runs. V2 shows **Loading…**, **On-device** or
  **Unavailable**. The reason is in the button's tooltip and under Start.
- **Loading V2:** the V2 models load in the background when the app starts, so choosing V2 later does not wait. If V2
  is chosen before they are ready, Start waits. If they fail to load, V2 is disabled and V1 still works.
- **V1 unavailable:** V1 stays selectable and Start stays enabled. The server may come back, and the session reports
  its own connection.

The switch is for the window. With `--headless`, `--demo`, `--scenario` or a bench `--local-server`, use one profile.

## Running the server version on AWS

The team's V1 deployment runs on one EC2 GPU instance with K3s, Redis Streams and Amazon RDS. Creating it, releasing
a version and connecting the desktop app are in [deploy/aws-v1/README.md](../deploy/aws-v1/README.md).

## Running the server version by hand on a single GPU host

On CUDA, V1 scores up to eight waiting AST audio windows in one forward pass.
An idle worker starts with the first available window. Backlogged windows share the next
pass, in arrival order, and each session receives its own scores. This applies to both
the Redis Streams deployment and a directly connected V1 server. CPU and int8 AST scoring
still process one window per call.

This is how V1 was first tested, on a RunPod Pod. Any Linux host with an NVIDIA GPU (a T4 is enough) and Python 3.12
works. **The server has no login of its own: never expose its port.** Expose only SSH, no HTTP port, and reach the
server through an SSH tunnel.

1. Create a host with a CUDA 12 image and about 20 GB of disk. Copy the repository and the model folder to it.
2. Make the three environments:

   ```sh
   python3.12 -m venv .venv-server && .venv-server/bin/pip install -r server/requirements.txt
   python3.12 -m venv .venv-ast && .venv-ast/bin/pip install -r server/requirements-ast.txt
   python3.12 -m venv .venv-face && .venv-face/bin/pip install -r server/requirements-face-convnext.txt
   ```

3. Start the server. It listens on `127.0.0.1:8765` and takes the GPU for AST; ConvNeXt runs on the CPU, or on the GPU with
   `onnxruntime-gpu`:

   ```sh
   PYTHONPATH=server .venv-server/bin/python -m encore_server --profile server --models models-server \
     --ast-python .venv-ast/bin/python --face-python .venv-face/bin/python
   ```

   On a GPU host, use `server/requirements-face-convnext-gpu.txt` for `.venv-face` and add `--face-device cuda`:
   the server then refuses to start if ConvNeXt would fall back to the CPU. The face worker prints
   `convnext providers: ...` either way.

   Without a GPU, the AST can run in int8 on the CPU (not yet validated on our clips). Install
   `server/requirements-ast-int8.txt` in `.venv-ast`, run `server/tools/ast_int8.py export --models models-server`,
   check it with `ast_int8.py compare --models models-server --clips DIR`, then start with `--ast-device cpu-int8`.
   Events then name the model `ast-lora-int8@sha256:...`.

   It prints the models with their digests and the levels. `nvidia-smi` should show the AST process;
   `--ast-device cuda:0` refuses to start without a GPU instead of using the CPU.
4. On the PC, open the tunnel and connect the desktop client with `--profile v1` to request WebP Q87 camera frames
   and mono Opus at 24 kbps. Image and audio codecs fall back independently when a peer lacks support. The
   unchanged client invocation uses RGB and PCM. On Linux install libopus0 on both ends for Opus.

   ```sh
   ssh -N -L 8765:127.0.0.1:8765 USER@HOST -p PORT
   ```

   With the tunnel running, start the client in a second terminal:

   ```sh
   PYTHONPATH=client .venv/bin/python -m encore_client --profile v1 --server ws://127.0.0.1:8765 --no-player --mic
   ```

Stop the host after use. Sessions live in the server's memory; clips stay on the PC. To run this profile in containers, use the [Compose V1 GPU override](../deploy/README.md#run-the-fine-tuned-v1-profile-on-a-gpu) or the [Kubernetes V1 overlay](../deploy/k8s/README.md#fine-tuned-v1-profile).

## Speed: int8 AST on a CPU, ConvNeXt on the GPU (2026-12-03)

**AST in int8 on a CPU (not yet validated on our clips).** [`server/tools/ast_int8.py`](../server/tools/ast_int8.py)
quantizes the linear layers of the merged AST to int8 with ONNX Runtime (`ast-int8.onnx`). On 2 threads of an x86
cloud CPU the worker answered a window in **27.5 ms instead of 103.5 ms (3.8× faster)**, and the file shrank from
341 MB to 87 MB. These timings used the AST's architecture with random weights, because our weights live on the team
server: speed does not depend on the weights, accuracy does. Scores moved by at most 0.027 on those weights. Before
int8 replaces fp32 anywhere, `ast_int8.py compare` must show on our evaluation clips that no event changes at the
server levels. If it holds, V1's sound model no longer needs a GPU: about 6 % of two CPU threads per 0.48 s hop.

**ConvNeXt on the GPU.** V1 first installed the CPU build of ONNX Runtime, so ConvNeXt ran on two CPU threads even on
a GPU host; that is the likely cause of the 46.2 ms face time against 13.5 ms for sound measured on RunPod. The image
now installs `onnxruntime-gpu` ([`requirements-face-convnext-gpu.txt`](../server/requirements-face-convnext-gpu.txt)),
the face worker logs the provider it got, and with `ENCORE_REQUIRE_GPU=1` the server refuses to start on the CPU. The
face time on AWS is still to be measured.

## Going back

Start the server without `--profile`. Nothing else has to change.
