# EM-11: YAMNet against AST on a larger FSD50K evaluation

Status (2026-11-29): the tooling and the two Kaggle notebooks are ready and tested without models
(`server/tests/test_em11_compare.py`). The models themselves have not run yet: the first Kaggle smoke
run is the first time the AST code meets torch. Section 6 will hold the results. Section 7 adds a
third notebook that fine-tunes YAMNet and measures it the same way.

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

Pending the Kaggle run. This section will hold the tables of `report.md` and what they mean for R2
and for the candidate reactions.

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

- The comparison's dev clips (section 2), split into 5 folds: each group is shuffled with seed 11
  and dealt out in turn, so every fold holds an even share of every group.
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
epochs. Every 10th training clip of each group is held out, and the epoch with the best mean AP on
those is kept. Epoch 0 is YAMNet as published, so a model that does not improve stays as published.
Training stops after 4 epochs without improvement. These settings were fixed before any result.

**Measured the same way.** Fold k's model scores only fold k's dev clips, so every dev clip is scored
by a model that never trained on it, and the levels come from those scores with section 3's rule.
Eval clips are scored by the average of the 5 fold models and replayed through `ServerSession` as in
section 3. The report puts `yamnet-head@dev` and `yamnet-full@dev` beside `yamnet@dev` and
`yamnet@v3`, with the bootstrap and McNemar tests against YAMNet. Windows are keyed by their audio,
so a window of pure digital silence is the same window in dev and eval streams; it keeps its eval
score (the analysis is given the eval files first).

**Levels above .9 (added after the first run).** The first full run of notebook 3 (2026-11-27,
commit `b026d47`) chose its levels from .01 to .9, as notebooks 1 and 2 did. The fine-tuned models'
levels came out at .8 or .9, the top of that range. Applause had no allowed level for either
fine-tuned model: at .9, 16.8 % of the dev cheering clips still opened it, more than the 10 %
allowed. So the range now also holds .85, .925, .95, .975 and .99. This changed after results were
seen, but only the list of levels to try: levels are still chosen on dev clips by the same rule,
for every model (YAMNet as published and AST included), and eval clips play no part in the choice.
Training and the eval scores are unchanged, so a run with the first run's output attached reuses
its models and score files and only redoes the analysis. The step at .85 can change YAMNet's own
gasp level too: at .8 gasp opened on 12 % of the dev breath and cough clips, so .9 was chosen.

**Limits.**

- The eval scores come from an average of 5 models; the server would run one. A model trained on
  every dev clip is the next step only if the result is worth it, and its levels would come from
  these out-of-fold scores.
- Section 3's limits hold: FSD50K recordings, not an audience in a living room, and labels per clip.
- If extra clips cannot be fetched, training goes on without them; `results/run.json` says so, and
  a later run trains those models again.

**Running it** (`server/tools/kaggle/em11-finetune.ipynb`, GPU T4 ×2)

1. Import the notebook as in section 5. Settings: Accelerator *GPU T4 x2*; Internet *On*;
   Environment *Pin to original environment*.
2. Add Input → Your Work → notebook 1's **full** output (the version notebook 2 used). Optional:
   also attach notebook 2's output of the same data. Its `banks/yamnet.npz` and
   `timing/yamnet-cpu2.json` are reused, which saves about 2 hours.
3. Save Version → *Save & Run All (Commit)*. The preflight takes about 15 minutes: the check, then
   every stage on a few clips (extra clips, folds, one epoch per variant on 2 folds, scoring, the
   analysis). A full run takes about 4 to 5 hours, less with notebook 2's output.
4. Download `results/report.md`, `results/report.json`, `results/training.json` (each fold's
   epochs and validation AP) and `results/check.json`.

To redo only the analysis (as after the levels change above), also attach the earlier notebook 3
run's output. Its 10 models and score files are reused; the check, the extra clips, the preflight
and the analysis run again, about an hour in all.

Notebook 2's rules hold here too. After `PREFLIGHT PASSED` the notebook always finishes. A run that
did not complete continues when its output is attached. Models are reused only when they were made
from the same prepared data with the extra clips, and score files only with the very models that
made them. `server/tests/test_em11_finetune.py` tests the clip choice, folds, training audio and
command line without TensorFlow. `server/tests/test_em11_notebooks.py` runs notebook 3 cell by cell
with stand-ins, as it does notebook 2.

```bash
python server/tools/em11_finetune.py code --out CODE
python server/tools/em11_finetune.py check --data DATA --code CODE --out results/check.json
python server/tools/em11_finetune.py extra --data DATA --out EXTRA
python server/tools/em11_finetune.py folds --data DATA --out folds
python server/tools/em11_finetune.py train --data DATA --code CODE --extra EXTRA --variant head --fold 0 --out models/head-0.h5 --device cuda:0
python server/tools/em11_compare.py score --data DATA --model yamnet-ft --code CODE --weights models/head-0.h5 --sets dev --selection folds/fold-0.json --device cuda:0 --out banks/head-dev-0.npz
python server/tools/em11_compare.py score --data DATA --model yamnet-ft --code CODE --weights models/head-0.h5,models/head-1.h5,models/head-2.h5,models/head-3.h5,models/head-4.h5 --sets curated,mixed,everyday --device cuda:0 --out banks/head-eval-0.npz
python server/tools/em11_compare.py analyze --data DATA --bank yamnet=banks/yamnet.npz --bank yamnet-head=banks/head-eval-0.npz,banks/head-dev-0.npz,banks/head-dev-1.npz,banks/head-dev-2.npz,banks/head-dev-3.npz,banks/head-dev-4.npz --timing timing/yamnet-cpu2.json --out results
```
