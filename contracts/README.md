# Event and control message contract (`encore.v1`)

Jira: [EM-1](https://hanyang-team-ldzgset2.atlassian.net/browse/EM-1) · Spec: [Submission B §IV](../documents/submission-b/sections/specifications.tex) · Status: **draft, needs review from PC, AI and server owners**

> **Summary** — This contract defines reaction event and sensor control messages exchanged between the PC and server. The schema is in `schema/`, seven executable fixtures are in `samples/`, and the reference implementation of the PC receiver rules is in `reference/`. EM-23 (session/event delivery), EM-2 (clip storage), and EM-24 (UI) can use these fixtures for development and testing. Please review the "Decisions that need review" section below.

## What is in this folder

| Path | What it is | Who uses it |
|---|---|---|
| `schema/messages.schema.json` | JSON Schema (draft 2020-12) for every message | Everyone: validate before sending and after receiving |
| `samples/*.json` | Seven scenarios: a message sequence plus the expected result | Server: emit these. PC/UI: feed these in instead of a live server |
| `reference/encore_contract.py` | Stdlib-only PC receiver: dedup, ordering, generations, R10 clip windows | PC client (EM-23), clip pipeline (EM-2) |
| `tests/test_contract.py` | Checks samples against the schema and the reference receiver | CI |

Run the checks from the repository root (Python 3.11+):

```sh
python -m pip install -r contracts/requirements-dev.txt
python -m unittest discover -s contracts/tests -v
```

## Messages

Every message is one JSON object in one WSS text frame, with `"schema": "encore.v1"`, a `kind` and a `session_id`. The one exception is `audio_chunk`: its JSON object is the header of a binary frame that also carries the audio (see [Audio frames](#audio-frames)). Unknown fields are rejected, so adding a field means changing the schema here first.

| `kind` | Direction | Purpose | Requirement |
|---|---|---|---|
| `playback_anchor` | PC → server | Title, epoch, position, rate and play state at a capture time, used to map capture time to content timecode | R3, R11 |
| `control_update` | PC → server | Camera, microphone or AEC turned on or off, with its new generation | R5, R8, R12 |
| `control_ack` | server → PC | Server applied, de-duplicated or rejected a control update | R5, R8 |
| `event_update` | server → PC | One committed change to one reaction event | R2, R3, R9, R10, R11 |
| `audio_chunk` | PC → server | Microphone audio, in a binary frame | R1, R2, R8, R9 |

Video is not part of this contract yet. It will reuse the same `session_id`, generation and `capture_ms` fields when it is added.

### Audio frames

Microphone audio goes to the server in binary WebSocket frames, so samples are not base64-encoded inside JSON. One frame is one chunk:

| Bytes | Content |
|---|---|
| 4 | Header length `N`, unsigned big-endian |
| `N` | UTF-8 JSON `audio_chunk` header, checked by the schema like any other message |
| 2 × `samples` | PCM: signed 16-bit little-endian, mono, 16 kHz (what YAMNet takes) |

| Header field | Meaning |
|---|---|
| `capture_ms` | Capture time of the first sample, on the PC monotonic clock. Sample `i` was captured at `capture_ms + i / 16`. |
| `generation` | Microphone generation the audio was captured in. Events found in it carry the same `generations.microphone`. |
| `chunk` | 0, 1, 2, … within one microphone generation. A skipped number is audio the PC dropped; a repeated one is a retry. |
| `samples` | Number of samples in the payload, at most 16 000 (1 s). The PC client sends 0.5 s chunks. |
| `aec` | Echo cancellation status of these samples. The server copies it into `event.source.aec`. |
| `seq` | The same PC message counter that anchors and controls use. |

`encode_audio_frame` and `decode_audio_frame` in `reference/encore_contract.py` build and check frames, so the client and the server use the same code. A frame whose payload length is not `2 × samples` is refused.

### `event_update` fields

| Field | Meaning |
|---|---|
| `cursor` | Per-session result cursor. Starts at 1, no gaps. The PC applies changes in cursor order. |
| `event.event_id` | Stable ID for one reaction. The same across updates, retries and reconnects. |
| `event.revision` | Increments with every change to the event. `OPEN` is always revision 1. |
| `event.phase` | `OPEN` (first threshold crossing) → `UPDATE`* → `FINAL` (interval closed, `end_ms` set). |
| `event.reaction.type` | `laughter`, `scream`, `gasp`, `cheering` or `applause`. Never changes for an event. |
| `event.reaction.confidence` | Model confidence for that class, 0–1. **Not** intensity. |
| `event.intensity` | Observable strength, 0–1: `audio` (RMS against room baseline), `visual` (the face score that supports this reaction, for the strongest face: smiling or laughing for laughter, cheering and applause, startled for scream and gasp), `combined = max(audio, visual)`. `null` = modality unavailable. |
| `event.capture.triggers_ms` | Every time the threshold was crossed, ascending. `[0]` is the trigger t0; the rest are re-fires. Revisions may only append. |
| `event.capture.start_ms` / `end_ms` | Reaction interval. `end_ms` is `null` until `FINAL`. |
| `event.generations` | Microphone and camera generation in effect at capture. `camera: null` = camera was off. |
| `event.playback` | `{"status": "mapped", epoch, content_id, title, timecode_start_ms, timecode_end_ms}` or `{"status": "pending"}` while no anchor exists. Never guessed. |
| `event.source` | Model ID, config version and AEC status (`active`, `warming_up`, `reference_unavailable`, `uncancelled`, `off`). A model loaded from files ends in its weights' SHA-256 prefix, e.g. `google/yamnet/1@sha256:c59c5744e1b92942`; the stand-in `loudness-standin` has none. |

All `*_ms` capture times are milliseconds on the **PC monotonic clock**. Network arrival time and wall-clock time are never used as capture time. Content timecode is `position_ms + rate × (t − anchor.capture_ms)` within one playback epoch.

## Receiver rules (PC side)

These are implemented in `reference/encore_contract.py` and exercised by the samples.

1. **Cursor order.** A cursor below the next expected one is a duplicate and is ignored. A cursor above it is held until the gap is filled. Reconnect resumes after the last applied cursor.
2. **One event per `event_id`.** Higher revision replaces the stored one. Equal revision is a duplicate. Lower revision is stale. Both are ignored.
3. **`FINAL` is final.** A higher revision after `FINAL` is a protocol error.
4. **Immutable fields.** `reaction.type`, `generations` and `capture.start_ms` never change. `triggers_ms` is only appended to.
5. **Generations.** Each sensor generation increments on every enable and every disable. A control with a generation that is not newer is rejected. A retried control with the same `idempotency_key` is ignored.
6. **Microphone off (R8).** A **new** event whose microphone generation is not the current enabled one is refused, so late results are never shown as new detections. An event that was already open may still be updated and closed.
7. **Camera off (R5, R10).** An event with `camera: null` is kept, but it has no clip. Footage from before the camera was enabled is never assumed: the missing part of the window is reported. If the camera stops before a clip's window ends, that clip is cancelled. Disabling the camera clears unsaved video.
8. **Audio (R8, R9).** Audio is sent only while the microphone is on, in its current generation; anything else is refused as stale. A repeated `chunk` in the same generation is ignored. Audio captured while the connection is down is dropped, not sent late, so the server never analyses stale audio as live; the skipped `chunk` numbers show the gap.
9. **Clip windows (R10).** From `triggers_ms`: each trigger `t` asks for `[t − 15 s, t + 10 s]`. A trigger whose interval touches the current clip moves its end to `t + 10 s` if that is later, so a burst of re-fires ends the clip 10 s after the last one. A clip is at most 1:30 (90 s). When it would pass that it is cut, and a continuation linked to it starts exactly where it ends: no footage is in two clips. The cut moves earlier if needed so the continuation is at least 0:15 (15 s) long; a clip from 0:00 re-triggered until 1:25 becomes 0:00–1:20 and 1:20–1:35. A trigger whose interval starts after the current clip ends starts a new, unlinked clip. Only the last clip of an event ever changes, so earlier parts can be exported while the event is still open.

`expected_status` in the samples is the status the clip should reach once EM-2 cuts and verifies the file: `pending` (event not `FINAL`), `ready`, `partial` or `unavailable`. The UI must not show a play link until the real file is finalized and checked.

## Samples

| File | Case | EM-1 checklist |
|---|---|---|
| `01_single_event.json` | Laughter, OPEN → UPDATE → FINAL, one 25 s clip | single event |
| `02_repeated_firing.json` | Scream re-fires merge into one clip that ends 10 s after the last re-fire | repeated firing |
| `03_refire_cap.json` | Continuous laughter passes the 1:30 cap: a 1:18 clip and a linked 0:15 continuation, back to back | repeated firing |
| `04_duplicate_delivery.json` | Same cursor twice, out-of-order cursors, replayed revisions after reconnect, retried control, wrong session | duplicate delivery |
| `05_camera_off.json` | Event with camera off; event 3 s after enabling (partial clip); camera stopped mid-clip | camera off |
| `06_microphone_off.json` | Microphone disabled while an event is open; a late new detection is refused | extra (R8) |
| `07_microphone_audio.json` | Audio upload: a retried chunk, a dropped chunk, an event found in the audio, chunk numbers restarting after microphone off and on | extra (R1, R2, R8) |

Audio bytes are not stored in the samples; an `audio_chunk` step lists only its frame's header, and the fake server and tests send silence of that length. Each sample has `messages` (`{"dir": "pc->server" | "server->pc", "msg": {...}}` in the order the PC sees them) and `expected` (the receiver's summary after replay). To use one as fake server output, send the `server->pc` messages in order.

## Decisions that need review

These choices are not spelled out in the specification. They are in the contract so work can start, and each one can change after review.

1. **Linked clip shape (R10, Chul). Decided:** a linked continuation starts exactly where the previous clip ended. The earlier `[t − 15 s, t + 10 s]` continuation overlapped the previous clip by up to 44 s, so a long laugh saved most of its footage several times.
2. **Camera stop cancels the whole clip (R5, Chul and Soyeon).** The spec says disabling the camera cancels clip jobs and clears unsaved video, so a clip whose window had not ended is `unavailable` and not trimmed to `partial`.
3. **Open events may close after microphone off (R8, Yujeong).** Only new events from the old microphone generation are refused.
4. **Normalized 0–1 scores (R3, Yujeong).** Confidence and all intensities are normalized to 0–1 by the server, so the UI can rank and display them without knowing the model.
5. **Audio format (R1, R2, server owner).** 16 kHz mono 16-bit PCM in 0.5 s chunks, in binary frames. This is YAMNet's input; Submission B R1 still says 32 kHz, which was the PANNs input. Echo cancellation runs at 48 kHz on the PC before resampling, so the server never resamples.
6. **Model naming.** `source.model` is a free string. The server appends `@sha256:` and 16 hex digits of each loaded model's digest (server/README.md), so the weights behind an event can be checked. The team chose YAMNet over PANNs on 2026-11-05 in Slack, but Submission B §III–IV still names PANNs. Nothing in this contract depends on which model is used.

## Changing the contract

Change the schema, a sample and the reference receiver in the same pull request, and keep `python -m unittest discover -s contracts/tests` green. A change that breaks existing samples needs a new `schema` value (`encore.v2`).

### Negotiated desktop analysis media

During WebSocket upgrade the server advertises `X-Encore-Face-Codec: jpeg`,
`X-Encore-Face-WebP: 1` and `X-Encore-Audio-Opus: 1` independently when available.
The desktop requests WebP Q87 by default with the V1 profile. For lower-bandwidth links, the client accepts `--webp-quality 80` or `--webp-quality 75`. The JPEG Q85 and RGB fallbacks and the independent Opus/PCM negotiation use the same wire formats at every quality.
Raw RGB has the form `EMV1 | u32 generation | u64 capture_ms | RGB24 | audio`; EMJ1 and EMW1
insert a u32 byte count before one JPEG or WebP image. All images decode to 320 × 180 × 3.

An EMO1 audio chunk starts with the four magic bytes, followed by the existing length-prefixed
audio header, a u16 pre-skip in 16 kHz samples, then repeated u16 lengths and 20 ms mono Opus
packets. Integers are big-endian. Each chunk initializes its own codec state. The receiver trims
the pre-skip and padding, returning exactly the header's PCM16 sample count on the capture clock.
An audio-only chunk uses the same format. Reconnect or a dropped chunk requires no previous packets.
