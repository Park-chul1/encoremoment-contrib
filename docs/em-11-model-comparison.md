# EM-11: YAMNet against AST on a larger FSD50K evaluation

Status (2026-11-29): the notebooks ran on Kaggle (2026-11-28 and 29). Section 6 has the results of the
comparison. Section 7 describes a third notebook that fine-tunes YAMNet, and has the results of its final
run: `yamnet-head` is better than the server's YAMNet by the bar set before the run, `yamnet-full` is not.
Section 8 describes a fourth notebook that fine-tunes AST with LoRA. Its first run (2026-11-30) ranks reactions better
than any other model here, but its levels were too strict; the notebook now chooses them from all dev clips.

`docs/em-11-evaluation.md` measured the server's detector (YAMNet, `detector-v3`) on 280 FSD50K eval
clips. Laughter recall is weak there (13 of 40). This comparison asks three questions on a much
larger set of clips:

1. Does a stronger audio model, AST (Audio Spectrogram Transformer), rank laughter, scream and gasp
   better than YAMNet?
2. At the false-alarm budget the detector already uses, how many more reactions would it find, and
   how much later or sooner?
3. How well could either model detect three candidate reactions: cheering, applause and shout/yell?

This is an evaluation only. The server, the detector and the contract still know laughter, scream
and gasp, and YAMNet stays the production model for the demo (team decision, 2026-11-26). The
candidate reactions are measured, not added.

The notebooks:

| | What it does | In the repository (`server/tools/kaggle/`) | On Kaggle |
|---|---|---|---|
| 1 | Prepares the clips | `em11-prepare.ipynb` | [modelcomparison-prepare](https://www.kaggle.com/code/skydish/modelcomparison-prepare) |
| 2 | Compares YAMNet and AST as published | `em11-compare.ipynb` | [modelcomparison-compare](https://www.kaggle.com/code/skydish/modelcomparison-compare) |
| 3 | Fine-tunes YAMNet (section 7) | `em11-finetune.ipynb` | [final-run-yamnet](https://www.kaggle.com/code/skydish/final-run-yamnet) |
| 4 | Fine-tunes AST with LoRA (section 8) | `em11-ast-finetune.ipynb` | [ast-final-run](https://www.kaggle.com/code/skydish/ast-final-run) |
| 5 | Fine-tunes ConvNeXt for faces ([face models](face-models.md)) | `em-face-convnext.ipynb` | [convnext-finetuning](https://www.kaggle.com/code/skydish/convnext-finetuning) |
| 6 | Trains the network on MediaPipe's numbers ([face models](face-models.md)) | `em-face-mediapipe.ipynb` | [mediapipe-finetuning](https://www.kaggle.com/code/skydish/mediapipe-finetuning) |

## 1. What is compared

| Variant | What runs | Where |
|---|---|---|
| `yamnet` | The server's own model on each 0.975 s window (`encore_server.models.YamnetModel`) | CPU, as on the server |
| `ast-pad10s` | AST on each window, its features padded to the 10.24 s input AST was trained on | T4 GPU |
| `ast-cut1s` | AST on each window with 100 feature frames, position embeddings cut to the middle 9 time patches (the original AST code's way to take short input). Not retrained. | T4 GPU |
| `ast-clip` | AST on the whole clip in 10.24 s pieces (the last one ends at the clip's end, overlapping the one before), highest score of the pieces. No windows, so no server path: ranking only | T4 GPU |

AST is `MIT/ast-finetuned-audioset-10-10-0.4593` from Hugging Face transformers, scores the sigmoid
of its 527 AudioSet outputs. YAMNet's scores are its own 521 class scores. Both use AudioSet's class
names, so each reaction is the highest score among the same classes for both models:

| Reaction | AudioSet classes | FSD50K labels that make a clip a positive |
|---|---|---|
| laughter | Laughter, Baby laughter, Giggle, Snicker, Belly laugh, Chuckle/chortle | Laughter, Giggle, Chuckle_and_chortle |
| scream | Screaming | Screaming |
| gasp | Gasp | Gasp |
| cheering | Cheering | Cheering |
| applause | Applause, Clapping | Applause, Clapping |
| shout | Shout, Bellow, Whoop, Yell, Children shouting | Shout, Yell |

The first three are the server's classes (`YAMNET_CLASSES`). The others were fixed before any result
was seen (`em11_compare.CLASSES`).

## 2. Data

- **Source:** FSD50K ([Zenodo 4060432](https://zenodo.org/records/4060432)). The eval split is measured;
  the dev split is only used to choose levels (and, in section 7, to fine-tune YAMNet). FSD50K keeps
  uploaders apart between the two.
- **Clips:** `docs/em-11-compare-clips.json`, made by `em11_compare.py select` from the labels
  (deterministic, seed 11). A clip joins the first group it fits, in the order below; clips carrying
  two reactions of different groups (say laughter and screaming) join none. The 8 ESC-50 clips EM-26
  ran stay out.

| Group | Labels (any of) | Not if labeled | Eval clips | Dev clips |
|---|---|---|---|---|
| laughter | Laughter, Giggle, Chuckle_and_chortle | Screaming, Gasp, Music | 236 | 300 |
| scream | Screaming | laughter labels, Gasp, Music | 113 | 252 |
| gasp | Gasp | laughter labels, Screaming, Music | 43 | 57 |
| cheering | Cheering | laughter labels, Screaming, Gasp, Music | 85 | 214 |
| applause | Applause, Clapping | the above, Cheering | 100 | 300 |
| shout | Shout, Yell | the above, Cheering, Applause, Clapping | 102 | 167 |
| speech | Speech | any reaction label, Music | 630 | 300 |
| music | Music | any reaction label, Human_voice | 300 (a fixed sample) | 300 |
| breath_cough | Breathing, Cough, Sigh, Sneeze | any reaction label, Music | 294 | 300 |
| everyday | every other clip with no reaction label | | 8 281 | 600 (a sample) |

  Eval holds every eligible clip: 1 903 in the groups and 8 281 everyday sounds (about 28 hours of
  eval audio in all). Dev holds up to 300 clips per group. The 280 clips of `docs/em-11-clips.json`
  are all inside the eval selection.
- **Streams:** as in `em11_eval.py`. Each clip alone, with 2 s of silence before and 3 s after
  (*clean*). Each eval reaction clip also over speech and over music, at +10 dB and 0 dB (679 clips,
  2 716 streams).
- **Where the audio comes from:** the Kaggle dataset `yousirui1/fsd50k` (version 1, 21.39 GB,
  licence shown as "Unknown", no source given). Because its origin is not stated, it is used only if
  its audio matches. `prepare` decodes clips from the copy and compares the decoded samples (SHA-256
  of 16-bit PCM at the file's own rate) with:
  1. the 695 clips EM-11 already downloaded from the Hugging Face mirror
     (`docs/em-11-compare-reference.json`); and
  2. 30 other clips fetched from the mirror `Fhrozen/FSD50k` at a pinned revision.

  If any clip differs, or none could be checked, the copy is not used and every clip comes from the
  mirror. A clip the copy lacks also comes from the mirror. `verify-report.md` records the outcome,
  every source and format, and whether the 16 kHz files equal the reference ones.
- **Licences:** each clip keeps its Freesound licence (CC0, CC-BY, CC-BY-NC or Sampling+). No audio is
  committed; the prepared clips live only in the Kaggle notebook's private output.

## 3. Method

The score stage runs each model once per distinct analysis window: exactly the windows
`ServerSession` makes from the stream (0.975 s every 0.48 s; a test checks they are the same), and
keeps the six reaction scores in a *bank*. The analysis then answers the questions without running
a model again.

1. **Ranking without thresholds.** A clip's score for a reaction is its highest window score while
   it plays. Average precision (AP) and ROC AUC per reaction on the eval clips, once on the curated
   groups and once with the everyday clips added as negatives. For each AST variant, the 95 %
   interval of its AP difference from YAMNet (2 000 paired bootstrap resamples, positives and
   negatives resampled apart, seed 11).
2. **Levels chosen on dev clips.** `em11_eval.py`'s rule, per model and reaction: the level (from
   .01 to .99; the steps above .8 were added later, see section 7) that finds the most dev clips of the reaction while no other dev group, everyday
   sounds included, opens it on more than 10 % of its clips. A clip that carries the reaction's own
   labels (a cheering clip that is also applause) does not count against it. Ties: fewest false
   opens, then the highest level. Scores are rounded to 3 decimals before the comparison, as the
   detector does.
3. **Eval clips through ServerSession.** Every eval stream is replayed through the real
   `ServerSession` with the bank as the model. Inside the analysis processes only, the detector
   tracks all six reactions. Four configurations:
   - `yamnet@v3`: the server today (detector-v3 levels; YAMNet's dev levels for the candidates);
   - `yamnet@dev`, `ast-pad10s@dev`, `ast-cut1s@dev`: each model at its own dev levels.

   For each: clips found (with a Wilson 95 % interval), found over playback, clips that opened the
   wrong reaction, false events per minute of speech, music and breathing, events per hour of
   everyday sound, events while only playback sounds, and the delay from the sound's onset to OPEN.
   The delay includes the model's measured time per window (YAMNet on 2 CPU threads, AST on a T4).
   The exact McNemar test compares each configuration with `yamnet@dev` on the same clips.
4. **Time per window.** One window at a time after a warm-up: YAMNet on 2 CPU threads (the cloud
   server) and on all threads; AST on a T4 (full and half precision) and on 2 CPU threads.
5. **Precision.** Everything is scored in full precision except `ast-pad10s` on the everyday clips,
   which uses half precision on the T4 to save quota. 2 000 windows are scored both ways; the report
   gives the largest difference and how many decisions would flip at the dev levels.
6. **Sanity check.** `em11_eval.py` (detector-v3) runs on the original 280 clips from this run's
   16 kHz files. Every row's opened reactions must equal the rows the laptop produced
   (`docs/em-11-compare-sanity.json`).

**Limits.** FSD50K clips are uploaded recordings, not an audience in a living room, and the labels are
per clip, so a delay is an upper bound. AST's delay assumes a GPU, which the cloud server does not
have (section 4 of the report gives its CPU time too). `ast-cut1s` uses AST outside the input length
it was trained on. The candidates' levels are chosen the same way as the product reactions', but
they are measurements, not product settings.

## 4. Pins

| What | Pin |
|---|---|
| FSD50K labels | `FSD50K.ground_truth.zip`, Zenodo 4060432, md5 `ca27382c195e37d2269c4c866dd73485` |
| Kaggle copy | `yousirui1/fsd50k`, version 1 (checked on every run, section 2) |
| Mirror | `Fhrozen/FSD50k`, revision `ccf1acaff12f3f4a4c10052dddafbb6d22152c9b` |
| YAMNet | `https://tfhub.dev/google/yamnet/1`, directory sha256 `c59c5744e1b92942f67d9c0c8c53cb69757d002007870c394e5d126af98c0b59` |
| AST | `MIT/ast-finetuned-audioset-10-10-0.4593`, revision `f826b80d28226b62986cc218e5cec390b1096902`, `model.safetensors` sha256 `ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d` (346 404 948 bytes) |
| Python | 3.12, in fresh `uv` environments (uv 0.9.5) |
| YAMNet packages | `server/requirements-yamnet.txt` (TensorFlow 2.18.1, the server's) |
| AST packages | `server/tools/kaggle/requirements-ast.txt` (torch 2.5.1, transformers 4.46.3) |

Every run saves each environment's full package list (`results/env-*.txt`), the code commit, the GPU,
CPU and driver, and each stage's times next to the results.

## 5. Running it on Kaggle

Two notebooks in `server/tools/kaggle/` (a third, for fine-tuning, is in section 7). Notebook 1
prepares the clips on a CPU and keeps them as a versioned output. Notebook 2 runs the models on two T4 GPUs and writes the report. Splitting them
keeps the hour of clip preparation off the GPU quota, and lets notebook 2 be re-run on the same
prepared clips.

**Before the first run**

- A Kaggle account with a verified phone number (Kaggle requires it for GPUs and internet access).
- Both notebooks clone the public repository at `REF = "main"` (first cell). Set `REF` to a branch,
  tag or commit only to try code that is not on `main` yet; a merged branch is deleted, so `main`
  (or a commit) is what keeps working.
- Import the notebooks again after they change: File → Import Notebook replaces the cells.

**Notebook 1: `em11-prepare.ipynb`** (CPU, no GPU quota)

1. Kaggle → Create → New Notebook → File → Import Notebook → upload `server/tools/kaggle/em11-prepare.ipynb`.
2. Settings: Accelerator *None*; Internet *On*; Environment *Pin to original environment*.
3. Add Input → Datasets → `yousirui1/fsd50k` (version 1).
4. Leave `SMOKE = True`. Save Version → *Save & Run All (Commit)*. It takes a few minutes.
5. Open the version's output: `verify-report.md` should say **Copy used: yes** and every reference clip
   should match. If the copy is not used, the clips come from the mirror instead (slower, about
   11 GB of downloads in the full run) and the report says why.
6. Set `SMOKE = False` and save a new version (about 30–60 minutes, more if the mirror is used).

**Notebook 2: `em11-compare.ipynb`** (GPU T4 ×2)

1. Import `server/tools/kaggle/em11-compare.ipynb` the same way.
2. Settings: Accelerator *GPU T4 x2*; Internet *On*; Environment *Pin to original environment*.
3. Add Input → Your Work → the **smoke** version of notebook 1's output. Do not attach FSD50K here.
4. Save Version → *Save & Run All (Commit)*. The smoke run takes about 30 minutes, most of it
   installing packages. Its last cell prints each bank's windows per second: a full run scores about
   335 000 distinct windows per window model, so this gives the full run's length.
5. Switch the input to notebook 1's **full** version and save a new version. A full run from nothing
   takes about 4 GPU hours; the free quota is about 30 GPU hours a week, and Kaggle shows what is
   left. A session may run for up to 12 hours.
6. From the version's output, download `results/report.md`, `results/report.json` and
   `results/verify-report.md`.

**Preflight: a broken stage shows in minutes, not hours.** Before any long stage, notebook 2 runs
every stage of the full run (each model and precision, whole clips, timing, the whole analysis) on a
small set of clips: one per group, plus each split's shortest and longest clip and the two whose last
10.24 s piece is shortest (the kind of clip that stopped the first full run after three hours). It
takes about 10 minutes. Watch the log for `PREFLIGHT PASSED`; if it does not appear, the notebook has
stopped and the error is above. To build that set yourself:
`em11_compare.py preflight --data DATA --out selection.json`, then pass `--selection selection.json`
to `score` and `analyze`.

**After the preflight, the notebook always finishes.** Kaggle keeps no output of a version that ends
in an error: the first full run's three hours of score files were lost that way. So after
`PREFLIGHT PASSED`, a failed stage is recorded and the stages that do not need it go on (a stage that
needs a missing file is recorded as *not run*, and so is the analysis when any score file is
missing). The last cell prints `RUN INCOMPLETE` with what failed, `results/run.json` has the same
list, and `logs/NAME.log` says why. Do not stop a run after the preflight: a stopped version may keep
nothing either.

**Continuing a run that did not complete.** Keep notebook 1's input and also attach that version's
output (Add Input → Your Work → notebook 2, that version; if Kaggle does not offer it, make a dataset
from the version's output and attach that). With `RESUME = True` (the default), every score file
made from the same prepared data is copied in and its stage is skipped (the log says *kept from an
earlier run*); files from other prepared data, or from a preflight, are not used. The cheap stages
run first (`ast-clip` and the sanity check, then `ast-cut1s`, then YAMNet with `ast-pad10s`), so a run
that fails late has the most to reuse.

`server/tests/test_em11_notebooks.py` runs notebook 2 cell by cell with stand-ins for the models,
checking every command it would give the tool and that a stage failing after the preflight still lets
the notebook finish, so a mistake in the notebook itself fails the tests before it can cost GPU hours.

**One stage at a time, anywhere** (for reference; each takes `--help`):

```bash
python server/tools/em11_compare.py prepare --source /path/to/fsd50k --out DATA --limit 3
python server/tools/em11_compare.py score --data DATA --model yamnet --out banks/yamnet.npz
python server/tools/em11_compare.py score --data DATA --model ast-cut1s --weights AST_DIR --device cuda:0 --shard 0/2 --out banks/cut1s-0.npz
python server/tools/em11_compare.py timing --data DATA --model yamnet --threads 2 --out timing/yamnet-cpu2.json
python server/tools/em11_compare.py sanity --data DATA --work /tmp/sanity --out results/sanity.json
python server/tools/em11_compare.py analyze --data DATA --bank yamnet=banks/yamnet.npz --bank ast-cut1s=banks/cut1s-0.npz,banks/cut1s-1.npz --timing timing/yamnet-cpu2.json --out results
```

## 6. Results

Notebook 2 ran on 2026-11-28 (commit `0f992c3`). Notebook 3 ran on 2026-11-28 (commit `b026d47`) and
again on 2026-11-29 with the wider level range (commit `3263d97`, section 7); the re-run reused the
first run's models and score files. Both use the same prepared data: 12 974 clips, 27.7 hours of
eval audio. All tables below come from those runs' `report.json`.

**Checks.**

- Both notebooks' first runs finished every stage (`run.json`: complete, nothing failed). Of the
  re-run only `report.json` and `report.md` were looked at. Their records of the score files (commit,
  finish time, and the SHA-256 of every model behind them) are identical to the first run's, so the
  models and scores are the same ones.
- YAMNet scored the same in all three runs: its AP, its levels, and the two server replays
  (`yamnet@dev`, `yamnet@v3`) are identical.
- The re-run changed no AP. It moved four levels, all of them of the fine-tuned models: head
  applause never → .975, head shout .9 → .85, full laughter .9 → .85, full applause never → .975.
  YAMNet's gasp level stayed .9 (at .85 it finds the same 5 dev clips with more false opens).
- `em11_eval.py` on the notebook machine reproduced the committed `detector-v3` rows exactly (1 520
  rows, 0 differ). Half precision flipped no AST decision on 2 054 windows.
- Notebook 2 ran with the levels .01–.9. No AST level came out at .9 or never, so the new steps
  could only have mattered for `ast-pad10s` gasp (.8), and they cannot find more dev clips than .8
  does. It was not re-run.

### Ranking without thresholds (AP, eval clips, clean)

*Curated / + everyday* as in section 3. Bold: the 95 % interval of the difference from YAMNet lies
above 0 (better); †: below 0 (worse). 43 gasp clips make that row noisy.

| Reaction | Positives | yamnet | ast-pad10s | ast-cut1s | ast-clip | yamnet-head | yamnet-full |
|---|---|---|---|---|---|---|---|
| laughter | 236 | 0.633 | **0.808** | **0.694** | **0.783** | **0.713** | **0.777** |
| laughter + everyday | 236 | 0.463 | **0.678** | **0.610** | **0.731** | **0.601** | **0.651** |
| scream | 113 | 0.718 | **0.812** | 0.713 | **0.825** | 0.768 | **0.810** |
| scream + everyday | 113 | 0.520 | **0.731** | 0.586 | **0.762** | 0.575 | 0.605 |
| gasp | 43 | 0.223 | 0.262 | **0.341** | **0.482** | **0.342** | **0.545** |
| gasp + everyday | 43 | 0.173 | 0.210 | **0.279** | **0.443** | 0.278 | **0.481** |
| cheering | 98 | 0.654 | 0.673 | 0.635 | 0.619 | 0.624 | **0.748** |
| cheering + everyday | 98 | 0.586 | 0.608 | 0.564 | 0.568 | 0.547 | **0.677** |
| applause | 192 | 0.892 | 0.900 | 0.895 | **0.935** | **0.910** | 0.859 |
| applause + everyday | 192 | 0.742 | 0.700 | 0.768 | **0.856** | **0.771** | 0.579† |
| shout | 169 | 0.307 | **0.383** | 0.348 | 0.359 | 0.363 | **0.435** |
| shout + everyday | 169 | 0.206 | **0.296** | **0.262** | **0.291** | 0.252 | 0.285 |

### Levels chosen on dev clips

Each cell: the level and, in brackets, the dev clips found at it. `never`: no level was allowed. The
`ast-*` levels come from notebook 2 with the old range.

| Reaction | yamnet | ast-pad10s | ast-cut1s | ast-clip | yamnet-head | yamnet-full |
|---|---|---|---|---|---|---|
| laughter | 0.175 (167/300) | 0.07 (236/300) | 0.08 (213/300) | 0.02 (251/300) | 0.8 (206/300) | 0.85 (265/300) |
| scream | 0.35 (162/252) | 0.175 (182/252) | 0.2 (132/252) | 0.07 (185/252) | 0.9 (161/252) | 0.9 (162/252) |
| gasp | 0.9 (5/57) | 0.8 (9/57) | 0.35 (19/57) | 0.6 (23/57) | 0.8 (11/57) | 0.8 (26/57) |
| cheering | 0.1 (88/214) | 0.05 (120/214) | 0.03 (133/214) | 0.02 (106/214) | 0.8 (126/214) | 0.8 (143/214) |
| applause | 0.35 (162/300) | 0.45 (133/300) | 0.7 (118/300) | 0.35 (126/300) | 0.975 (166/300) | 0.975 (199/300) |
| shout | 0.275 (1/167) | 0.2 (12/167) | 0.175 (8/167) | 0.125 (10/167) | 0.85 (40/167) | 0.9 (83/167) |

### Eval clips through ServerSession: clips found, clean

`yamnet@v3` is the server today: detector-v3's levels for laughter, scream and gasp (0.25, 0.2 and
0.3). The others use their own dev levels. The scream and gasp levels of detector-v3 are lower than
the 10 % rule of section 3 allows (at .2 scream opens on 15 % of dev cheering clips; at .3 gasp
opens on 37 % of dev breath and cough clips). They are team decisions (2026-11-26).

| Reaction | yamnet@v3 | yamnet@dev | ast-pad10s@dev | ast-cut1s@dev | yamnet-head@dev | yamnet-full@dev |
|---|---|---|---|---|---|---|
| laughter | 104/236 (44%) | 118/236 (50%) | 155/236 (66%) | 135/236 (57%) | 142/236 (60%) | 151/236 (64%) |
| scream | 78/113 (69%) | 59/113 (52%) | 79/113 (70%) | 46/113 (41%) | 59/113 (52%) | 42/113 (37%) |
| gasp | 22/43 (51%) | 7/43 (16%) | 8/43 (19%) | 19/43 (44%) | 11/43 (26%) | 13/43 (30%) |
| cheering | 44/85 (52%) | 44/85 (52%) | 52/85 (61%) | 50/85 (59%) | 47/85 (55%) | 49/85 (58%) |
| applause | 58/100 (58%) | 58/100 (58%) | 51/100 (51%) | 47/100 (47%) | 51/100 (51%) | 20/100 (20%) |
| shout | 2/102 (2%) | 2/102 (2%) | 5/102 (5%) | 1/102 (1%) | 14/102 (14%) | 9/102 (9%) |

### False events

Laughter, scream, gasp, cheering, applause or shout opened on a recording that has none.

| Where | yamnet@v3 | yamnet@dev | ast-pad10s@dev | ast-cut1s@dev | yamnet-head@dev | yamnet-full@dev |
|---|---|---|---|---|---|---|
| speech, events per minute | 0.25 | 0.18 | 0.19 | 0.3 | 0.25 | 0.16 |
| music, events per minute | 0.11 | 0.11 | 0.08 | 0.05 | 0.08 | 0.0 |
| breath_cough, events per minute | 3.22 | 1.19 | 0.37 | 0.76 | 0.85 | 0.71 |
| everyday, events per hour | 13.6 | 8.6 | 6.5 | 4.7 | 6.0 | 4.6 |
| playback alone, events per minute | 0.19 | 0.13 | 0.06 | 0.12 | 0.13 | 0.04 |

### Found over playback (+10 dB / 0 dB)

| Reaction | Playback | yamnet@v3 | yamnet@dev | ast-pad10s@dev | ast-cut1s@dev | yamnet-head@dev | yamnet-full@dev |
|---|---|---|---|---|---|---|---|
| laughter | speech | 74 / 47 of 236 | 88 / 61 of 236 | 123 / 90 of 236 | 104 / 83 of 236 | 123 / 93 of 236 | 129 / 98 of 236 |
| laughter | music | 63 / 40 of 236 | 80 / 54 of 236 | 121 / 90 of 236 | 90 / 66 of 236 | 104 / 71 of 236 | 137 / 101 of 236 |
| scream | speech | 45 / 22 of 113 | 29 / 13 of 113 | 39 / 26 of 113 | 18 / 8 of 113 | 19 / 11 of 113 | 23 / 11 of 113 |
| scream | music | 34 / 20 of 113 | 26 / 13 of 113 | 50 / 35 of 113 | 7 / 3 of 113 | 26 / 15 of 113 | 33 / 9 of 113 |
| gasp | speech | 9 / 7 of 43 | 3 / 2 of 43 | 2 / 1 of 43 | 14 / 7 of 43 | 0 / 2 of 43 | 4 / 2 of 43 |
| gasp | music | 8 / 6 of 43 | 0 / 1 of 43 | 3 / 2 of 43 | 8 / 6 of 43 | 2 / 2 of 43 | 5 / 2 of 43 |

### Delay from onset to OPEN, median / p90 (found clips, clean)

Includes the model's time per window: YAMNet and the fine-tuned models 6.1–6.4 ms on two CPU
threads; `ast-cut1s` 10.7 ms and `ast-pad10s` 89.4 ms on a T4 GPU.

| Reaction | yamnet@v3 | yamnet@dev | ast-pad10s@dev | ast-cut1s@dev | yamnet-head@dev | yamnet-full@dev |
|---|---|---|---|---|---|---|
| laughter | 1.34 / 7.75 s | 1.28 / 8.97 s | 0.98 / 5.21 s | 0.97 / 5.51 s | 1.24 / 6.6 s | 0.97 / 3.46 s |
| scream | 0.76 / 3.0 s | 0.84 / 3.82 s | 0.78 / 5.43 s | 0.84 / 3.5 s | 0.79 / 4.49 s | 0.97 / 2.41 s |
| gasp | 0.69 / 3.04 s | 4.09 / 21.78 s | 1.68 / 12.11 s | 1.08 / 5.69 s | 0.97 / 6.03 s | 1.01 / 8.72 s |
| cheering | 1.01 / 4.58 s | 1.01 / 4.58 s | 1.08 / 4.52 s | 1.27 / 4.44 s | 1.08 / 7.17 s | 1.01 / 4.51 s |
| applause | 1.01 / 3.09 s | 1.01 / 3.09 s | 0.92 / 2.59 s | 1.44 / 5.54 s | 1.29 / 4.73 s | 1.99 / 8.88 s |
| shout | 6.78 / 7.89 s | 6.78 / 7.89 s | 3.46 / 8.26 s | 6.18 / 6.18 s | 3.06 / 5.18 s | 1.99 / 4.92 s |

On two CPU threads a window takes `ast-cut1s` 141 ms (23 times YAMNet's 6.1 ms) and `ast-pad10s`
1.67 s, longer than the 0.975 s window it covers. Their delays above use the GPU times.

### Dev levels on eval clips

Share of dev clips found at the chosen level → share of eval clips found (clean, through the
server):

| Reaction | yamnet | ast-pad10s | ast-cut1s | yamnet-head | yamnet-full |
|---|---|---|---|---|---|
| laughter | 56% → 50% | 79% → 66% | 71% → 57% | 69% → 60% | 88% → 64% |
| scream | 64% → 52% | 72% → 70% | 52% → 41% | 64% → 52% | 64% → 37% |
| gasp | 9% → 16% | 16% → 19% | 33% → 44% | 19% → 26% | 46% → 30% |
| cheering | 41% → 52% | 56% → 61% | 62% → 59% | 59% → 55% | 67% → 58% |
| applause | 54% → 58% | 44% → 51% | 39% → 47% | 55% → 51% | 66% → 20% |
| shout | 1% → 2% | 7% → 5% | 5% → 1% | 24% → 14% | 50% → 9% |

For YAMNet, `ast-pad10s`, `ast-cut1s` and `yamnet-head` the eval share is between 14 points below
and 11 points above the dev share. For `yamnet-full` it is below on every reaction, by 9 (cheering)
to 46 points (applause). Two possible causes, neither tested: (a) the dev levels come from the five
fold models one at a time, while the eval scores are their average, which pulls high scores down;
(b) FSD50K dev clips of one uploader may lie in several folds, so the out-of-fold dev scores may be
optimistic. The final run (section 7) removes both: the final model scores eval alone, and an
uploader's clips are all in one fold.

### What this says

- **AST ranks better than published YAMNet** for laughter, and for scream with the pad10s or clip
  variant. For gasp, `ast-clip` and `ast-cut1s` are better; for applause only `ast-clip` is, and for
  cheering none of the variants is.
- **`yamnet-full` comes close to AST at YAMNet's cost.** Its AP is within about 0.03 of the best AST
  variant on laughter and scream, and it is the best of all models on gasp, cheering and shout (all
  curated clips). It is worse than published YAMNet on applause with everyday sounds (0.579 against
  0.742).
- **Laughter found (clean)** goes from 44 % on the server today to 50 % for YAMNet at its dev level,
  57 % (`ast-cut1s`), 60 % (`yamnet-head`), 64 % (`yamnet-full`) and 66 % (`ast-pad10s`).
  `yamnet-full` also has the fewest false events on everyday sounds (4.6 per hour, against 13.6 for
  the server today).
- **R2's targets** (`docs/em-28-acceptance.md`: laughter ≥ 30 %, scream ≥ 45 %, gasp ≥ 50 %; at most
  one false event per minute of speech or music; median delay ≤ 1.5 s) are met on this larger set
  only by the server today (44 %, 69 %, 51 %; 0.25 and 0.11 per minute; 1.34, 0.76 and 0.69 s). Gasp
  is at the edge: 22 of 43 clips. No configuration at its own dev levels reaches the gasp target,
  and `ast-cut1s` and `yamnet-full` also miss the scream target. The 10 % rule (no other group opens
  on more than 10 % of its clips) is stricter than detector-v3's levels. The server today opens on
  breath and cough clips at 3.22 events per minute; 110 of those 132 events are gasp.
- **Levels chosen on dev do not carry over to eval for `yamnet-full`** (subsection above): on eval it
  finds 9 (cheering) to 46 points (applause) fewer of the clips than on dev, against −14 to +11
  points for the other models. Its levels, and what it finds at them, need care until the cause is
  settled.
- **Candidate reactions** (cheering, applause, shout) on published YAMNet at its dev levels:
  cheering 52 % and applause 58 % of the clips found; 61 % of cheering clips also open applause.
  Shout is not detectable: 2 %, and at most 14 % for the fine-tuned models. This says what could be
  detected; it does not add reactions.

### Limits

- The clips are FSD50K recordings, not an audience with a microphone and an echo canceller. See
  section 3.
- 43 gasp eval clips and 57 dev clips: gasp levels and recall are noisy.
- Everything else in section 7's limits.

## 7. Fine-tuning YAMNet (notebook 3)

YAMNet stays the production model (team decision, 2026-11-26). So the other way to find more
reactions is to adapt YAMNet itself: same network, same input, same time per window on the
server's CPU. Notebook 3 trains two variants and measures them exactly as section 3 measures every
model, beside YAMNet as published.

**What is trained.** Both start from YAMNet's published weights, loaded into YAMNet's own Keras code
(`tensorflow/models`, commit `c14bf9a`, every file's SHA-256 pinned in `em11_finetune.CODE`):

- `yamnet-head`: only the last layer (the 1024-value embedding to the 521 class scores) is trained.
- `yamnet-full`: every layer is trained; the batch-norm statistics stay as published.

A reaction's score is still the highest score among its classes (section 1). So a fine-tuned model
drops in where the server's YAMNet is, and the analysis charges it YAMNet's measured time per window.

Before anything is trained, `check` runs YAMNet's Keras code with the published weights against the
TF Hub YAMNet the server runs, on 200 real analysis windows (CPU). The largest score difference must
be at most 0.01, and the batched log-mel features must equal the official ones
(`results/check.json`). The weights file has no published digest; this check is what ties it to the
pinned TF Hub model.

**Training clips.**

- The comparison's dev clips (section 2), split into 5 folds. In the runs of section 6 each group was
  shuffled with seed 11 and dealt out in turn; since the final run (below) an uploader's clips stay
  in one fold.
- More FSD50K dev clips that the comparison does not use, from the pinned mirror: every one with a
  reaction label, and 3 000 without (seed 11). The dev groups already hold every eligible scream,
  gasp, cheering and shout clip, so the extra positives are laughter and applause beyond the
  300-clip cap and clips that carry a reaction but join no group (laughter over music, say). Never a
  clip of the comparison's selection, and never one of the 8 clips EM-26 ran.
- Eval clips are never trained on.

**Training.** A clip gives a random 10 s piece (a shorter clip, all of it). Half of them play over a
random speech or music training clip at +10 or 0 dB, as the eval's playback streams do. FSD50K
labels whole clips, so a clip's score for a reaction is its highest patch score, and the loss is
binary cross-entropy on that, with positives weighted up for the rarer reactions (at most 10 times).
Adam with learning rate 1e-3 (head) or 5e-5 (full), batches of 32, at most 30 (head) or 12 (full)
epochs. A tenth of the training clips of each group is held out, and the epoch with the best mean AP
on those is kept. Epoch 0 is YAMNet as published, so a model that does not improve stays as published.
Training stops after 4 epochs without improvement. These settings were fixed before any result.

**Measured the same way.** Fold k's model scores only fold k's dev clips, so every dev clip is scored
by a model that never trained on it, and the levels come from those scores with section 3's rule.
In the runs of section 6, eval clips were scored by the average of the 5 fold models; in the final run
the final model scores them. They are replayed through `ServerSession` as in section 3. The report
puts `yamnet-head@dev` and `yamnet-full@dev` beside `yamnet@dev` and `yamnet@v3`, with the bootstrap
and McNemar tests against YAMNet. Windows are keyed by their audio, so a window of pure digital
silence is the same window in dev and eval streams; it keeps its eval score (the analysis is given
the eval files first).

**Levels above .9 (added after the first run).** The first full run of notebook 3 (2026-11-28,
commit `b026d47`) chose its levels from .01 to .9, as notebook 2 did. The fine-tuned models'
levels came out at .8 or .9, the top of that range. Applause had no allowed level for either
fine-tuned model: at .9, 16.8 % of the dev cheering clips still opened it, more than the 10 %
allowed. So the range now also holds .85, .925, .95, .975 and .99. This changed after results were
seen, but only the list of levels to try: levels are still chosen on dev clips by the same rule,
for every model (YAMNet as published and AST included), and eval clips play no part in the choice.
Training and the eval scores are unchanged, so a run with the first run's output attached reuses
its models and score files and only redoes the analysis. In that re-run YAMNet's own levels did not
change (gasp: .85 finds the same dev clips as .9 with more false opens, and .8 opens 12 % of breath and
cough clips). The results are in section 6.

**Final run: the models to try on the server (2026-11-29, commit `0ac5e52`).** The runs of section 6 could not
say whether the fine-tuned models' levels hold: eval was scored by an average of five models, while the
server runs one, and a fold model could be tested on clips by people it trained on. One run now trains
the final models, compares them with the server's YAMNet and writes them as the server loads them.

1. *Folds by uploader.* FSD50K's metadata (`FSD50K.metadata.zip`, Zenodo 4060432, pinned MD5) says who
   uploaded each dev clip; `uploaders` turns that into a number per uploader and drops the names. All
   clips of an uploader are in one fold, and the groups are spread over the folds as evenly as that
   allows (`results/folds.json` has the counts). A fold's model trains on none of its uploaders' clips,
   the extra clips included, and the clips that choose its epoch are by other uploaders than the ones it
   trains on. FSD50K's eval clips are by uploaders who are not in dev, so dev and eval now differ in the
   same way. The 10 fold models are trained again; models of earlier runs are not reused.
2. *Final models.* `models/VARIANT-final.h5` trains on every dev clip and every extra clip, with nothing
   held out, for the median of the five fold models' best epochs. It scores the eval clips. Its levels
   come from the fold models' dev scores, as before.
3. *Levels at detector-v3's false-open budget.* detector-v3's scream and gasp levels allow more false
   opens than the 10 % rule, and its laughter level fewer, so `@dev` and `yamnet@v3` are not on equal
   terms. `yamnet-head@v3budget` and `yamnet-full@v3budget` use another level for laughter, scream and
   gasp: the one that finds the most dev clips while neither the worst other group nor the total number
   of false opens on dev is higher than YAMNet's at detector-v3's level. Eval clips play no part in the
   choice. The candidate reactions keep their dev levels.
4. *Comparison.* The report's first table puts each final model at those levels beside the server today,
   on the eval clips through `ServerSession`: found, clips only one of the two finds (exact McNemar),
   false events, found over playback and delay. Section 7 of the report gives, for every configuration,
   the same counts on dev and on eval (on whole clips, without `ServerSession`), and those of each fold
   model alone (`--single`): whether the levels carry over to new uploaders, and to the final model.
   `results/clip-scores.npz` has every clip's scores by every model, so later questions about levels
   need no new run.
5. *Export.* `export/yamnet-VARIANT.tar.gz` is a SavedModel with the TF Hub YAMNet's interface. The
   server's own `YamnetModel` loads it in the notebook, and its scores on 200 real analysis windows must
   be within 0.001 of the weights' (`results/export-VARIANT.json`, with the digest the server logs).

The bar was set before the run: a final model is better than the server today if, at detector-v3's
budget, it finds significantly more laughter (McNemar p < .05) and not significantly fewer screams or
gasps, with no more false events of any of the three reactions.

### Results of the final run

Every stage finished (`run.json`: complete, nothing failed; about 2.1 hours, with YAMNet's score file and
timing reused). `check` passed (largest score difference 6.9e-6) and both exports passed (at most 1.4e-6
from the weights). The final models trained on 6 758 clips, the head for 14 epochs (folds: 12, 14, 13, 15,
22) and the full model for 9 (folds: 10, 9, 1, 10, 5). YAMNet's own numbers (AP, levels, `yamnet@v3`) are
the ones of section 6.

Eval clips, clean, through `ServerSession`, at detector-v3's false-open budget. *False events*: that
reaction on speech, music, breath-and-cough and everyday recordings (26.0 hours).

| | Level | Found today | Found | Only it / only today | p | False events today | False events |
|---|---|---|---|---|---|---|---|
| `yamnet-head` laughter | 0.85 | 104/236 (44 %) | 135/236 (57 %) | +33 / −2 | < .0001 | 98 | 74 |
| `yamnet-head` scream | 0.85 | 78/113 (69 %) | 74/113 (65 %) | +8 / −12 | .50 | 113 | 55 |
| `yamnet-head` gasp | 0.6 | 22/43 (51 %) | 27/43 (63 %) | +9 / −4 | .27 | 215 | 175 |
| `yamnet-full` laughter | 0.9 | 104/236 (44 %) | 154/236 (65 %) | +58 / −8 | < .0001 | 98 | **132** |
| `yamnet-full` scream | 0.7 | 78/113 (69 %) | 84/113 (74 %) | +14 / −8 | .29 | 113 | **189** |
| `yamnet-full` gasp | 0.275 | 22/43 (51 %) | 21/43 (49 %) | +7 / −8 | 1.0 | 215 | 56 |

**Against the bar.** `yamnet-head` passes: significantly more laughter, screams and gasps not
significantly fewer, fewer false events of all three. `yamnet-full` fails: more false laughter and more
false screams than today.

**`yamnet-head` against R2's targets.** 57 %, 65 % and 63 % found (targets 30, 45 and 50 %); 0.26 false
laughter, scream or gasp events per minute of speech and 0.03 of music (target: at most 1; the server
today: 0.23 and 0.03; section 6's 0.25 and 0.11 also count the candidate reactions); median delay 1.34, 0.82 and 0.59 s (target: at most 1.5 s).

**Over playback** it finds more laughter in all four conditions (355 of 944 against 224); gasps barely
change (31 of 172 against 30).

**What `yamnet-head` does not improve.**

- Screams: four fewer of 113 found (not significant). Over speech at +10 dB it finds 35 against 45
  (+5 / −15, p = .04, not corrected for the 15 comparisons of this kind). Over the other three playback
  conditions the differences are −3, +1 and +2.
- Speech: the fewer false events come from everyday sounds (267 → 164 events of the three reactions) and
  from breath and cough (132 → 109). On speech there are 30 instead of 26: laughter 6 → 13, gasp 12 → 15,
  scream 8 → 2.
- Gasp against breathing: 26 % of the breath-and-cough clips still open gasp (28 % today).

**Do the levels carry over?** For `yamnet-head`, as well as YAMNet's own do. Found on dev → on eval:
laughter 58 → 57 %, scream 79 → 65 % (YAMNet 81 → 69 %), gasp 54 → 63 %; the final model is inside the
range of the five fold models alone (laughter 51–57 %, scream 63–77 %, gasp 53–67 %), and opens on as
many other clips as YAMNet at its level (laughter 69 and 69) or fewer. For `yamnet-full` what it finds
carries over (65 → 65 %, 75 → 74 %, 51 → 49 %), but how many other clips it opens on does not follow from
its fold models (laughter 116 against 88 on average, scream 160 against 108, gasp 50 against 152), and those
differ widely from each other (laughter found 43–69 %). The gap of section 6 is gone, so it probably came
from the shared uploaders, the average of five models, or both.

**What `yamnet-full` shows.** It ranks best on clean curated clips (laughter 0.781, gasp 0.457, cheering
0.776), and finds the most over playback (laughter 466 of 944, screams 238 of 452 against 121). With the
everyday clips as negatives it is no better than the head on laughter (0.599 against 0.601) and below
published YAMNet on screams (0.497 against 0.520) and applause (0.622 against 0.742). Stricter levels could
lower its false events, but choosing them now would be choosing on the eval clips.

**The model on file.** `export/yamnet-head.tar.gz`: SavedModel
`google/yamnet/1@sha256:1068ab4bbaac638f`, full digest
`1068ab4bbaac638f3b1ab93300fb31d644948c8091d6e0ef0b3dd238dc5635a7` (recomputed from the downloaded file,
equal to `export-head.json`). The server's published YAMNet is `c59c5744e1b92942`.

**Trying the final model on the server.** `--profile device` loads it with its own levels
([the two versions](app-versions.md)). Without a profile the server loads any folder of that form:
`python -m encore_server --model yamnet --yamnet-path FOLDER`. Uploading the folder alone is not enough:

- The levels. The fine-tuned scores are much higher than the published model's, so at today's levels the
  head model opens far too often: laughter at 0.25 on 46 % of the eval speech clips (1 % for YAMNet),
  scream at 0.2 on 11 %, gasp at 0.3 on 10 % (whole clips, `results/clip-scores.npz`). Two places hold
  levels: `DetectorConfig` (detector-v3), and `TabRules` (`server/encore_server/fusion.py`), which decides
  laughter instead of `DetectorConfig` whenever the face model is loaded, so always under
  `deploy/start-server.sh`: 0.25 alone, or 0.10 with a smile. **The measurements above replay without the
  face model, so they do not cover the smile rule.** On dev, the
  false-open budget of YAMNet at 0.10 gives 0.6 for the head model (243 of 300 found, against 201); the
  smile rule itself can only be tried live.
- The bundle. `deploy/start-server.sh` takes the one SavedModel under `models/tfhub/` and checks
  `reports/model-sha256.txt`, so the folder replaces the published one there and the manifest and its
  digest are made again.

FSD50K clips keep their Freesound licences; some are CC-BY-NC or Sampling+. Whether a model trained on
them may be used is to be settled before it serves anyone outside the team.

**Limits.**

- The eval clips have been looked at in every run, so they are not a fresh test set. Nothing is chosen
  on them, but the decision to train final models came from their results, and so does the choice of
  `yamnet-head` over `yamnet-full`.
- A final model's levels come from its fold models' scores, not its own: it has no dev clips left to be
  measured on. Section 7 of the report shows whether that holds on eval.
- Section 3's limits hold: FSD50K recordings, not an audience in a living room, and labels per clip.
- If extra clips cannot be fetched, training goes on without them; `results/run.json` says so, and
  a later run trains those models again.

**Running it** (`server/tools/kaggle/em11-finetune.ipynb`, GPU T4 ×2)

1. Import the notebook as in section 5. Settings: Accelerator *GPU T4 x2*; Internet *On*;
   Environment *Pin to original environment*.
2. Add Input → Your Work → notebook 1's **full** output (the version notebook 2 used). Optional:
   also attach notebook 2's output of the same data, or an earlier output of this notebook. Its
   `banks/yamnet.npz` and `timing/yamnet-cpu2.json` are reused, which saves about an hour.
3. Save Version → *Save & Run All (Commit)*. The preflight takes less than 15 minutes: the check, then
   every stage on a few clips (extra clips, folds, one epoch per variant on 2 folds and for the final
   models, the export, scoring, the analysis). A full run took about 2.1 hours (2026-11-29, YAMNet's score
   file reused; without it, add about an hour).
4. Download `results/report.md`, `results/report.json`, `results/run.json` (what was reused, and what
   failed), `results/training.json` (each model's epochs and validation AP), `results/check.json`,
   `results/folds.json`, `results/export-*.json` and `results/clip-scores.npz`, and the two models in
   `export/`.

To redo only the analysis, also attach the earlier run's output. Its 12 models and score files are
reused when they were made with the same folds; the check, the preflight, the export and the analysis run
again. The extra clips are only fetched again when a model still has to be trained.

Notebook 2's rules hold here too. After `PREFLIGHT PASSED` the notebook always finishes. A run that
did not complete continues when its output is attached. Models are reused only when they were made
from the same prepared data and folds with the extra clips (a final model only with the fold models
its epochs came from), and score files only with the very models that made them.
`server/tests/test_em11_finetune.py` tests the clip choice, folds, training audio and command line
without TensorFlow; training and the export itself run only on Kaggle, first in the preflight.
`server/tests/test_em11_notebooks.py` runs notebook 3 cell by cell with stand-ins, as it does notebook 2.

```bash
python server/tools/em11_finetune.py code --out CODE
python server/tools/em11_finetune.py check --data DATA --code CODE --out results/check.json
python server/tools/em11_finetune.py extra --data DATA --out EXTRA
python server/tools/em11_finetune.py uploaders --out uploaders.json
python server/tools/em11_finetune.py folds --data DATA --uploaders uploaders.json --out folds
python server/tools/em11_finetune.py train --data DATA --code CODE --extra EXTRA --uploaders uploaders.json --variant head --fold 0 --out models/head-0.h5 --device cuda:0
python server/tools/em11_finetune.py train --data DATA --code CODE --extra EXTRA --uploaders uploaders.json --variant head --all --epochs-from models/head-0.json,models/head-1.json,models/head-2.json,models/head-3.json,models/head-4.json --out models/head-final.h5 --device cuda:0
python server/tools/em11_finetune.py export --data DATA --code CODE --weights models/head-final.h5 --out yamnet-head --report results/export-head.json
python server/tools/em11_compare.py score --data DATA --model yamnet-ft --code CODE --weights models/head-0.h5 --sets dev --selection folds/fold-0.json --device cuda:0 --out banks/head-dev-0.npz
python server/tools/em11_compare.py score --data DATA --model yamnet-ft --code CODE --weights models/head-0.h5 --sets curated,everyday --device cuda:0 --out banks/head-single-0.npz
python server/tools/em11_compare.py score --data DATA --model yamnet-ft --code CODE --weights models/head-final.h5 --sets curated,mixed,everyday --device cuda:0 --out banks/head-eval-0.npz
python server/tools/em11_compare.py analyze --data DATA --bank yamnet=banks/yamnet.npz --bank yamnet-head=banks/head-eval-0.npz,banks/head-dev-0.npz,banks/head-dev-1.npz,banks/head-dev-2.npz,banks/head-dev-3.npz,banks/head-dev-4.npz --single yamnet-head=banks/head-single-0.npz,banks/head-single-1.npz,banks/head-single-2.npz,banks/head-single-3.npz,banks/head-single-4.npz --timing timing/yamnet-cpu2.json --out results
```

## 8. Fine-tuning AST with LoRA (notebook 4)

Status: run twice on 2026-11-30, the second time with five models to choose the levels (results below). This is for a
second, server-only version of the app (AST for sound), beside the YAMNet one. On 2026-12-01 the team agreed to both
versions, which are in the app now ([the two versions](app-versions.md)).

AST ranks reactions better than YAMNet on whole clips, but loses much of that on the server's 0.975 s windows
(section 6: gasp AP .341 on 1 s input, .482 on whole clips). It was pretrained on 10 s. Notebook 4 adapts it to
the short window and to the six reactions, with more gasps to learn from.

**What is trained.** One kind of model, `ast-lora`, starting from `ast-cut1s` (section 1). The one to keep is trained
without fold 0; four more, each without one of the folds 1 to 4, only serve to choose the levels:

- LoRA adapters (rank 6) on the query and value matrices of all 12 layers: 221 184 numbers.
- A new output layer with one score per reaction (4 614 numbers). Its rows start as AST's own rows for
  Laughter, Screaming, Gasp, Cheering, Applause and Shout, so before training it is close to `ast-cut1s`
  (which takes the highest of several classes per reaction).
- Everything else is frozen. The file is about 1 MB and goes on top of the published AST
  (`models/ast-lora.safetensors`). On load the adapters are merged into the weights, so the time per window is
  `ast-cut1s`'s, and the analysis charges it that.

The input is what the server would give it: the 0.975 s window every 0.48 s, padded to 100 frames (1 s).

**Training clips.**

- The comparison's dev clips outside one fold (section 7's folds by uploader; each of the five models leaves out one),
  and the same extra FSD50K dev clips as in section 7, without the held-out fold's uploaders.
- Gasps from **Freesound**, chosen by rules only; nobody listens to them. The title must say "gasp" (not
  "gasping"), title and tags must not name another sound (breathing, coughing, screaming, music, animals, sexual
  sounds and so on), 0.3 to 10 s, at most 8 per uploader, CC0 or CC BY only (no NC, no Sampling+). Never a clip
  of FSD50K (dev or eval), an FSD50K eval uploader, or an uploader of the held-out fold or the validation
  clips. Some will be mislabelled.
- **VocalSound**: up to 300 each of coughs, sneezes, sniffs and throat clearing as "not a reaction", and up to
  300 sighs, which count as "no reaction" except for gasp, where they are ignored. No laughs: FSD50K has many
  already, and VocalSound's are posed. Dropbox switches the authors' link off at times (it was off on 2026-11-30);
  then a copy of the authors' 44.1 kHz archive on Hugging Face is used (`YuxinXie/VocalSound`, uploaded by someone else, as
  large as the authors state, pinned by revision and SHA-256). `results/training.json` says which one it was.
- **Zeroth-Korean**: up to 600 utterances of Korean speech, played behind clips. They are not training clips.
- Eval clips are never trained on.

Loss weights for the rarer reactions are computed from these counts. No clip is repeated.

**Training.** A clip gives a random 5 s piece. A shorter clip starts at a random point of the window grid. Half
of them play over a background at +10 or 0 dB (half of the backgrounds are Korean speech), and each is up to
6 dB louder or quieter. A clip's score is its highest window score; the loss is binary cross-entropy.
AdamW, learning rate 5e-4 (adapters) and 1e-3 (output layer), batches of 16, 4 epochs, mixed precision. A tenth
of the FSD50K training clips (by uploader) is held out; the epoch with the best mean AP on it is kept, and epoch 0
(nothing trained) is one of them. These settings were fixed before any result. The saved file, merged into a fresh
AST, must give the model's own outputs, or the training stage fails.

**Measured the same way.** The levels come from all dev clips, each scored by the model that never trained on it, with
section 3's rule and at detector-v3's false-open budget (`ast-lora@v3budget`, YAMNet's budget on the same clips). The
model without fold 0 scores the eval clips through `ServerSession`; the other four do not. If a model's training fails,
its fold's dev clips are left out and the report says so. The report compares it with the server today, `yamnet-head`
(section 7's final run) and `ast-cut1s`. Section 7's bar is used again: significantly more laughter (McNemar
p < .05), not significantly fewer screams or gasps, and no more false events of any of the three.

### Results of the first run (one model, levels from fold 0's dev clips)

Run on 2026-11-30 with the code of `77180cd`: every stage finished (preflight 3 min, training clips 21, training 35,
scoring 21, analysis 51). Trained on 6 687 clips, the best of 4 epochs was the second (validation mAP .805, .567
before training). Of the added sources, 70 Freesound gasps, 1 500 VocalSound clips (from the Hugging Face copy, since
Dropbox was off) and 600 Zeroth utterances were used.

Ranking (AP, eval clips, clean; in brackets with the everyday clips as negatives):

| Reaction | `yamnet` | `ast-cut1s` | `ast-lora` |
|---|---|---|---|
| laughter | .633 (.463) | .694 (.610) | **.840** (.727) |
| scream | .718 (.520) | .713 (.586) | **.838** (.744) |
| gasp | .223 (.173) | .341 (.279) | **.611** (.518) |
| cheering | .654 (.586) | .635 (.564) | **.828** (.774) |
| applause | .892 (.742) | .895 (.768) | **.960** (.803) |
| shout | .307 (.206) | .348 (.262) | **.424** (.316) |

Eval clips, clean, through `ServerSession`, at detector-v3's false-open budget (levels from fold 0's dev clips):

| | Level | Found today | Found | Only it / only today | p | False events today | False events |
|---|---|---|---|---|---|---|---|
| laughter | 0.975 | 104/236 (44 %) | 111/236 (47 %) | +34 / −27 | .44 | 98 | 20 |
| scream | 0.9 | 78/113 (69 %) | 62/113 (55 %) | +9 / −25 | .009 | 113 | 12 |
| gasp | 0.7 | 22/43 (51 %) | 32/43 (74 %) | +14 / −4 | .03 | 215 | 100 |

Over playback (four conditions, 944, 452 and 172 clips): laughter 34 % (today 24 %), scream 38 % (27 %), gasp 56 % (17 %).
Median delay 1.26, 0.83 and 0.46 s.

- **The bar was not met.** It finds no more laughter than today (p = .44) and significantly fewer screams (p = .009).
- **The levels are too strict.** Fold 0 has 12 gasp dev clips. At 0.85 one of them, 8 % of that group, opens
  laughter, above YAMNet's 6.7 %: the next allowed level was 0.975. The eval clips show what the ranking allows:
  at no more false opens than today, levels picked on the eval clips find 67 %, 83 % and 81 %. That is not a result of the
  method, only a reason to choose the levels from all dev clips.
- **`yamnet-head` of that run is not the final one.** Both outputs of notebook 3 were attached and the notebook took the
  first run's (the average of five fold models). The comparison with the server today is not affected, the one with
  `yamnet-head` is. The notebook now uses only scores of notebook 3's final model, and stops if there are none.

### Results of the second run (five models, levels from all dev clips)

Run on 2026-11-30 with the code of `7f8fc32`. The model is the first run's; the four others only gave the levels (all
2 790 dev clips, each scored by the model that never trained on it). Ranking is therefore the first run's table. Eval clips,
clean, through `ServerSession`, at detector-v3's false-open budget:

| | Level | Found today | Found | Only it / only today | p | False events today | False events | Over playback today | Over playback |
|---|---|---|---|---|---|---|---|---|---|
| laughter | 0.85 | 104/236 (44 %) | 170/236 (72 %) | +70 / −4 | < .0001 | 98 | **104** | 224/944 (24 %) | 556/944 (59 %) |
| scream | 0.7 | 78/113 (69 %) | 84/113 (74 %) | +14 / −8 | .29 | 113 | 37 | 121/452 (27 %) | 265/452 (59 %) |
| gasp | 0.7 | 22/43 (51 %) | 32/43 (74 %) | +14 / −4 | .03 | 215 | 100 | 30/172 (17 %) | 97/172 (56 %) |

Median delay 0.96, 0.76 and 0.46 s. Events of any of the six reactions on everyday sounds: 7.6 per hour (today's levels:
13.6); on breath and cough 56 against 132; on speech 38 against 29, of which laughter 25 against 6.

- **It misses the bar by one condition.** Significantly more laughter, no fewer screams and gasps, fewer false screams and
  gasps, but 104 false laughter events against 98. The team uses it nevertheless (2026-12-01).
- The five models' training differs in one source: the kept one had VocalSound from the 44.1 kHz copy (every speaker), the
  four others from the authors' 16 kHz archive (its training part), the same number of clips.
- At the dev levels for the candidates it finds 66 of 85 cheering clips (YAMNet 44) and 48 of 100 applause clips
  (YAMNet 58). The app's levels for these two are others ([the two versions](app-versions.md)).

**Limits.**

- One recipe, without a control: the report cannot say how much the new gasps, the negatives or the Korean speech
  helped on their own, only what the whole recipe gives.
- The levels come from five models and are used with one of them. Section 7's head model shows that this can hold
  (its levels come from its folds too), not that it does here.
- The eval clips of the first run have been looked at (above). The rule for the levels was not changed after that: it
  is section 3's, on dev clips only.
- The delay charged is AST's time per window on a T4. On two CPU threads it is 129 to 141 ms per window, so a server
  without a GPU cannot serve many streams; whether it has a GPU is a separate question.
- Section 7's limits hold: the eval clips have been looked at in every run, and they are not a living-room audience.
- Licences: the Freesound gasps are CC0 or CC BY (`results/training.json` lists author, licence and link of each
  under `added.credits`), VocalSound and Zeroth are CC BY-SA 4.0 and CC BY 4.0, and FSD50K's open question (section 7)
  stays. Settle them before the model serves anyone outside the team.

**Running it** (`server/tools/kaggle/em11-ast-finetune.ipynb`, GPU T4 ×2)

1. Get a free API key at https://freesound.org/apiv2/apply and add it in the notebook under Add-ons → Secrets as
   `FREESOUND_KEY` (attached to the notebook). Without it, it trains without the Freesound gasps and the report
   says so. The key is sent only to the Freesound API and is never printed.
2. Import the notebook as in section 5. Settings: Accelerator *GPU T4 x2*; Internet *On*; Environment *Pin to
   original environment*.
3. Add Input → Your Work → notebook 1's **full** output and **notebook 3's final output** (both required).
   Notebook 2's output is optional; without it AST as published is scored again (about 25 minutes). **An earlier output of
   this notebook** keeps its model without fold 0 and the scores of that model, so only the other four are trained.
   Notebook 3's output must be its final run's: the scores of its final model (`yamnet-ft:head-final`) are required, and
   an older output's are never used.
4. Save Version → *Save & Run All (Commit)*. It takes about 2 hours with an earlier output of this notebook attached, 3 to
   4 without. The preflight runs every stage on
   a few clips first (its comparison leaves out the clips over playback: with few clips they get other playback than
   in notebook 3's files), with the real training batch size. After `PREFLIGHT PASSED` the notebook always finishes.
   A source that fails (a moved link, say) is recorded in `results/run.json` and training goes on without it.
   Every download must be as long as the server announced and match its checksum where one is known; one that is cut
   off or refused for now is tried again, five times in all. FSD50K's label and metadata files come from Zenodo once, at the start.
5. Download `results/` and `models/`.

A run that did not complete continues when its output is attached. A model is reused only when it was made from the
same prepared data, folds and held-out fold, with the extra clips, with as many epochs, and with every added source (a
missing Freesound key excepted, while the key is still missing), and its score files only with that very model.
`results/training-folds.json` has the epochs of all five.

`server/tests/test_em11_ast.py` tests the added clips, the training sounds and the loss weights without torch or
the network; the LoRA training runs only on Kaggle, first in the preflight. `server/tests/test_em11_notebooks.py`
runs notebook 4 cell by cell with stand-ins.

```bash
FREESOUND_KEY=... python server/tools/em11_ast.py added --out ADDED
python server/tools/em11_ast.py train --data DATA --weights AST --uploaders uploaders.json --fold 0 --extra EXTRA --added ADDED --out models/ast-lora.safetensors --device cuda:0
python server/tools/em11_compare.py score --data DATA --model ast-lora --weights AST --adapter models/ast-lora.safetensors --sets curated,mixed,everyday --device cuda:0 --out banks/ast-lora-eval-0.npz
python server/tools/em11_compare.py score --data DATA --model ast-lora --weights AST --adapter models/ast-lora.safetensors --sets dev --selection folds/fold-0.json --device cuda:0 --out banks/ast-lora-dev.npz
# and for k = 1 to 4: train with --fold k into models/ast-lora-fold-k.safetensors and score fold-k.json into banks/ast-lora-dev-k.npz
python server/tools/em11_compare.py analyze --data DATA --bank yamnet=banks/yamnet.npz --bank yamnet-head=... --bank ast-cut1s=... --bank ast-lora=banks/ast-lora-eval-0.npz,banks/ast-lora-dev.npz,banks/ast-lora-dev-1.npz,... --timing timing/yamnet-cpu2.json --timing timing/cut1s-t4.json --out results
```
