# Face models: ConvNeXt on the server, MediaPipe on the device

Two notebooks train and test what the app's camera could add to the sound:

| | Server version | On-device version |
|---|---|---|
| Notebook | 5, `server/tools/kaggle/em-face-convnext.ipynb` (GPU) | 6, `server/tools/kaggle/em-face-mediapipe.ipynb` (CPU) |
| On Kaggle | [convnext-finetuning](https://www.kaggle.com/code/skydish/convnext-finetuning) | [mediapipe-finetuning](https://www.kaggle.com/code/skydish/mediapipe-finetuning) |
| Faces found by | YuNet (MIT) | MediaPipe Face Landmarker, as published |
| Scores from | ConvNeXt-Tiny on 112 px face crops, every layer trained | a network of 1,858 weights on the Landmarker's numbers |
| File to keep | `models/convnext.onnx` (about 110 MB) | `models/mediapipe-head.json` (a few dozen KB) |

Status: run on 2026-11-30 (results below). Since 2026-12-01 both are in the app, each in its version, with lower levels
than the report's ([the two versions](app-versions.md)).

## What the models are for

The app sends one 320x180 frame with each 0.5 s of sound. Without a profile the server reads one number from it, MediaPipe's smile
(the mean of both mouth corners, the strongest of up to four faces). A smile of 0.20 lets weaker laughter (0.10) open an
event. The server waits at most 80 ms for the face after the sound is ready (`FACE_GRACE_S`). A face only supports a
sound; it never changes which reaction it is.

Both models give two scores per face:

- `laugh`: smiling or laughing. It takes the place of MediaPipe's smile.
- `startled`: surprised or scared. A still picture cannot tell a gasp from a scream, so it is one score.

They describe what a face shows, not what the person feels.

## Data

| Source | Used for | Labels | Split by | Licence |
|---|---|---|---|---|
| FER2013 (35,887 grey 48 px faces, Kaggle `deadskull7/fer2013`) with FER+ labels (Microsoft) | `laugh`, `startled` | shares of 10 taggers (happiness; surprise + fear) | the published Training / PublicTest / PrivateTest | Kaggle page: CC0; FER+: MIT |
| CelebA (Kaggle `jessicali9530/celeba-dataset`): 24,000 training pictures, 2,000 each for validation and test | `laugh` | smiling or not, mouth open or not, as many of each | person, as published | non-commercial research |
| RAVDESS speech videos (Zenodo 1188976): 24 actors | `laugh`, `startled` | happy; surprised, fearful; calm, sad, angry, disgusted and neutral as "neither" | actor: 12 / 4 / 8 | CC BY-NC-SA 4.0 |
| GRID videos (Zenodo 3625687): 12 talkers, 40 clips each | "neither": a person who only talks | – | talker: 6 / 2 / 4 | CC BY 4.0 |

- CelebA says nothing about `startled`; its pictures are left out of that score's loss and test.
- A RAVDESS "happy" line of normal intensity is often not smiled. It is tested but not trained on.
- FER+ pictures count as a positive from half of the taggers and as a negative up to a fifth; between, they are not tested.
- RAF-DB, AffectNet and AM-FED are not used: they need a signed request.
- Kaggle's two datasets are checked before anything else (columns, number of rows, the order against FER+, the number of
  pictures per group). Zenodo archives are checked by MD5 and deleted once their frames are written.

**The frames.** Every picture is put into a 320x180 frame the way the app sends it. A clip gives one frame per 0.5 s. In
training the person is at a random distance and the room is often dark; a clip's first and last frame are left out (actors
start and end neutral). Held-out clips are seen in four conditions: `near` (the picture fills the frame), `middle` (half),
`far` (0.28) and `dim` (0.75, lit by a screen). Pictures (FER, CelebA) are faces of 16 to 90 px. All of it comes from
a fixed seed per picture, so both notebooks test on the same frames. `results/data.json` holds the digest of the data.

## Training

All settings were fixed before any result. Both notebooks draw 60,000 faces per epoch (FER 45 %, CelebA 25 %, RAVDESS 20 %,
GRID 10 %), use binary cross-entropy on the soft labels with rarer positives weighted up (at most 4 times), and keep the
epoch with the best mean AP on the validation people.

- **ConvNeXt-Tiny** (`timm/convnext_tiny.fb_in22k_ft_in1k`, Apache-2.0, pinned): 8 epochs, batches of 128, AdamW with
  learning rate 1e-4 (each earlier stage 0.75 times the next), weight decay 0.05, mixed precision. Crops are mirrored,
  shifted, turned, made brighter, darker or grey, or partly covered. A training face that YuNet misses is cropped where it
  is known to be. The eyes turn the crop, never the mouth. The ONNX file takes uint8 crops, has the normalization inside, and must
  give PyTorch's scores on real crops (difference below 0.001), or the export fails.
- **The network on MediaPipe** (numpy only): the Landmarker's 52 expression scores and the head's yaw, pitch and roll,
  standardized, one hidden layer of 32, two scores. 60 epochs, batches of 512, Adam. Half of the faces are mirrored. The saved JSON holds
  everything needed to run it and must give the trained network's scores when it is read back.

## Test

Only people that no model trained on: 8 RAVDESS actors, 4 GRID talkers, FER2013's PrivateTest, CelebA's test pictures.
A clip counts as the server would see it: its strongest face in its best frame. **A face that the finder misses is a miss
of the model**, so each model is tested with its own finder, at every distance. Each score's level is chosen on the
validation people with the audio models' rule: at most 10 % of every other group may open, and of those levels the one that
finds the most. Today's smile is measured the same way twice: at a level chosen like the others' (`today`) and at the server's 0.20.

The report gives, per condition, the share of frames with a face, the clips found, the worst group opened falsely and the
AP; for the pictures the same per source. Notebook 5 also times YuNet and ConvNeXt on two CPU threads with one and four
faces (against the 80 ms) and on the GPU.

**The bar, set before any result.** In `near`, the model finds significantly more laugh clips of the 8 held-out actors than
today's smile at its own level (McNemar p < .05), with no more false opens on the other clips. `startled` has no bar: there is
nothing today to compare it with (the report's stand-in is made from wide eyes, raised brows and an open mouth).

## Results (2026-11-30)

Laugh clips found of 64 (8 held-out actors) and false opens of 576 other clips, each at its own level:

| | Level | near | middle | far | dim | False opens, near | AP near / middle / far / dim |
|---|---|---|---|---|---|---|---|
| MediaPipe's smile (`today`) | 0.76 | 39 | 40 | 0 | 30 | 50 | .544 / .512 / .099 / .509 |
| ConvNeXt | 0.96 | 41 | 46 | 44 | 45 | 20 | .682 / .781 / .725 / .706 |
| Network on MediaPipe | 0.985 | 29 | 27 | 0 | 19 | 12 | .647 / .647 / .099 / .627 |
| MediaPipe's smile (`today at 0.20`) | 0.20 | 62 | 57 | 0 | 56 | 245 | as `today` |

- **Neither passes the bar.** ConvNeXt finds 41 against 39 (p = .75) with 20 false opens against 50. The network finds
  fewer, 29 against 39 (p = .002), with 12 against 50.
- **ConvNeXt ranks better everywhere and works far away**, where MediaPipe finds a face in 1 % of the frames and YuNet in
  all. On pictures (faces of 16 to 90 px) it finds 59 % of the CelebA smiles, MediaPipe's smile 16 %.
- **The levels of the report are strict** (0.96, 0.985): neutral faces of a few actors decide them. The app uses lower ones,
  since a face only supports a sound.
- `startled`: AP near .626 (ConvNeXt), .519 (network), .367 (the stand-in).
- Time on two CPU threads: YuNet 4 ms, ConvNeXt 20 ms for one face and 67 ms for four, within the 80 ms. On a T4 10 ms.

## Limits

- The people are acted (RAVDESS) or photographed (FER, CelebA), not an audience watching something. Dark rooms and
  distance are made from bright, close pictures.
- Face and sound together are not tested.
- `laugh` is also a smile without a sound; that is why it only supports the sound.
- The 64 laugh clips of 8 actors are not independent of each other; the test treats them as if they were.
- A clip's frames all have the clip's label, also those where the actor's face is at rest.
- Whether the models work equally well for different groups of people is not measured.
- CelebA and RAVDESS are for non-commercial use, and RAVDESS asks to share alike. Settle this before a model serves
  anyone outside the team.
- ConvNeXt needs either a GPU or a small enough number of faces on the CPU; the timing decides. A server without
  either keeps today's smile.

## Running them

Both can run at the same time, also next to notebook 4. Neither needs another notebook's output.

1. Kaggle → Create → New Notebook → File → Import Notebook → upload the `.ipynb` file.
2. Settings: Accelerator *GPU T4 x2* (notebook 5) or *None* (notebook 6); Internet *On*; Environment *Pin to original
   environment*. No input or secret is needed: the notebook attaches the two Kaggle datasets itself.
3. Save Version → *Save & Run All (Commit)*. About 1 to 1.5 hours each, more when Zenodo is slow (about 18 GB are
   read). The preflight runs every stage on a few pictures first. After `PREFLIGHT PASSED` the notebook always finishes;
   `results/run.json` says what failed, if anything.
4. Download `results/` and `models/`. The items files in `results/` hold every score; with the other notebook's output attached,
   a later run puts both models into one report (only when both were made from the same data).

If `PREFLIGHT PASSED` does not appear within about 20 minutes, look at the log instead of waiting. The first runs
(2026-11-30, code `b939921`) stood still for five hours in the preflight's MediaPipe step. A worker that cannot start was
replaced without end, and its error stayed hidden because a command's output is shown when it ends. The likely error:
MediaPipe imports matplotlib, which refuses the `MPLBACKEND` that a notebook sets for its children. The faces command now
sets a backend without a display, and a worker that cannot start or dies ends it with its error. The notebooks did not
change.

`server/tests/test_face_models.py` tests the data, the test and the small network without OpenCV, MediaPipe, torch or
the network; `server/tests/test_em11_notebooks.py` runs both notebooks cell by cell with stand-ins. ConvNeXt, YuNet and
MediaPipe themselves run only on Kaggle, first in the preflight.

```bash
python server/tools/face_data.py model yunet --out yunet.onnx
python server/tools/face_data.py prepare --out DATA --tmp TMP --fer fer2013.csv --celeba CELEBA
python server/tools/face_data.py faces --data DATA --detector yunet --model yunet.onnx --out FACES
python server/tools/face_convnext.py train --data DATA --faces FACES --weights convnext.safetensors --out models/convnext.safetensors
python server/tools/face_convnext.py export --data DATA --faces FACES --model models/convnext.safetensors --out models/convnext.onnx
python server/tools/face_head.py train --data DATA --faces FACES_MEDIAPIPE --out models/mediapipe-head.json
python server/tools/face_eval.py analyze --items results/items-today.json --items results/items-convnext.json --out results
```
