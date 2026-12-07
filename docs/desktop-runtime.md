# Desktop runtime and model training

The desktop samples the audience camera at 320 × 180 and the microphone at 16 kHz mono. The client also retains recent footage on disk. Only the smaller analysis stream goes to the detector. The resulting clip uses the local recording.

```mermaid
flowchart TB
    cap["Desktop camera and microphone"] --> ring["Local rolling disk buffer"]
    cap --> path{"Inference profile"}
    path -->|V1 · remote WebSocket| heavy["Server · AST and ConvNeXt"]
    path -->|V2 · in-process queue| light["Device · YAMNet and MediaPipe"]
    heavy --> events["EM-11 reaction events"]
    light --> events
    events -->|Capture timestamps| export["GStreamer WebM export"]
    ring --> export
    events -->|Accepted by client| local["Client SQLite delivery log"]
    heavy -->|FINAL history| outbox["Server SQLite outbox"]
    outbox --> pg["Amazon RDS PostgreSQL"]
```

## Where each model comes from

The Kaggle notebooks train the models offline. The runtime loads the exported artifacts from a model folder. The packaging tool and the profile loader check their SHA-256 digests.

| Profile and input | Training data | Fine-tuned component | Artifact |
|---|---|---|---|
| Server sound · notebook 4 | FSD50K, additional Freesound gasps and VocalSound examples. Zeroth-Korean speech provides background augmentation. | Audio Spectrogram Transformer (AST), query/value LoRA adapters and classification head | `ast-lora.safetensors` with the base AST |
| Server faces · notebook 5 | FER2013 with FER+ labels, CelebA, RAVDESS and GRID | A published YuNet detector crops faces for a fine-tuned ConvNeXt-Tiny | `convnext.onnx` with `yunet.onnx` |
| Device sound · notebook 3 | FSD50K development set | Classification head on YAMNet embeddings | `yamnet-head/` SavedModel |
| Device faces · notebook 6 | Same face datasets and splits as notebook 5 | A small network takes 52 blendshape scores and 3 head-pose values from the published MediaPipe Face Landmarker | `mediapipe-head.json` with `face_landmarker.task` |

The online rules combine strong sound, or weaker sound with the corresponding face score, for laughter, scream, gasp, cheering and applause. The team evaluated the audio and face models independently. [Audio experiments](em-11-model-comparison.md) · [Face experiments](face-models.md) · [Model assembly and launch commands](app-versions.md)

[Measured upload sizes at Q87, Q80 and Q75](v1-upload-quality.md) · [GPU deployment on Compose or Kubernetes](../deploy/README.md#run-the-fine-tuned-v1-profile-on-a-gpu)

## How the desktop and detector exchange data

| Direction | Message | Purpose |
|---|---|---|
| PC → detector | Paired camera sample and audio chunk, or audio only | V1 with `--profile v1` requests WebP Q87 and 24 kbps Opus. Use `--webp-quality 80` or `75` to reduce the image payload. Older peers fall back independently to JPEG/RGB and PCM. V2 queues the raw PCM and optional RGB frame directly in the desktop app. |
| Detector → PC | `event_update` | Each revision carries an event ID, phase, reaction, intensity and capture timestamps. OPEN starts an event, repeat detections can produce UPDATE, and FINAL closes it. The PC exports once the post-trigger interval is available. |
| Detector → PC | `control_ack`, `demo_scores` | Sensor controls receive acknowledgements. Eligible analysis windows can also deliver live scores for the UI. |

Client SQLite records local session activity. WebM files and the JSON clip index remain on the PC. The V1 server on AWS records history: finalized event metadata enters a durable server-side SQLite outbox and is written to Amazon RDS PostgreSQL. Locally, `--record-history` turns on the same path for any PostgreSQL database. [Wire contract](../contracts/README.md) · [Server history](../deploy/README.md)

Start V2 with `--profile v2 --models PATH --face-python PYTHON`. The earlier `--local-server device` option selects the same in-process worker. Up to two media chunks can wait while inference runs. When a third arrives, it replaces the oldest waiting chunk. Reaction events return to the desktop session in memory.
