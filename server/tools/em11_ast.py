#!/usr/bin/env python3
"""EM-11 AST fine-tuning: AST adapted to the six reactions with LoRA, measured like the comparison.

docs/em-11-model-comparison.md (section 8) explains the method; it runs on Kaggle
(server/tools/kaggle/em11-ast-finetune.ipynb). The model is ``ast-cut1s`` of the comparison: AST pretrained
on AudioSet (em11_compare.PINS), its time position embeddings cut to the 0.975 s window of the server, padded
to 1 s. Everything is frozen except LoRA adapters (rank 6 on the query and value matrices) and a new output
layer with one score per reaction, which starts from AST's own weights for the matching AudioSet classes.

The model to keep (no control, no second arm) trains on the comparison's dev clips outside fold 0, more FSD50K
dev clips the comparison does not use, and the clips ``added`` fetches, and scores the eval clips. The same model
is trained again without each other fold; each scores the dev clips of the fold it never heard, so the levels
come from all dev clips.

Stages (each takes --help):

    added    fetch the added training clips: gasps from Freesound (not in FSD50K, not by its eval uploaders),
             VocalSound coughs, sneezes, sniffs and throat clearing (not a reaction) and sighs, and Korean speech
             (Zeroth) to play behind clips. A source that fails is recorded and training goes on without it.
    train    train the adapters; writes MODEL.safetensors and its .json

Scoring is ``em11_compare.py score --model ast-lora --weights AST --adapter MODEL.safetensors``; the comparison
is ``em11_compare.py analyze --bank ast-lora=...``.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import em11_compare as core  # noqa: E402
import em11_eval as em11  # noqa: E402
import em11_finetune as ft  # noqa: E402

RATE = em11.RATE
WINDOW, HOP = 15_600, 7_680  # samples: the server's 0.975 s window every 0.48 s
FRAMES = 100  # AST input: the window's 96 log-mel frames padded to 100 (1 s)
CROP = 5 * RATE  # audio per training clip and step: 10 windows
VAL_MAX = 30 * RATE
GAIN_DB = 6.0  # a training clip plays up to this much louder or quieter
KOREAN_SHARE = 0.5  # of the backgrounds, when there is Korean speech to play

LORA_RANK, LORA_SCALE = 6, 1.0
# One AudioSet class per reaction: where the new output layer's row starts (the published AST's own weights).
START_CLASS = {r: core.CLASSES[r][0] for r in core.REACTIONS}
HYPER = {"lr_lora": 5e-4, "lr_head": 1e-3, "weight_decay": 0.01, "epochs": 4, "batch": 16, "mix": 0.5, "dropout": 0.1,
         "warmup": 0.05, "val_every": 10, "pos_weight_max": 10.0, "rank": LORA_RANK}

SOURCES = ("freesound", "vocalsound", "zeroth")
FREESOUND_API = "https://freesound.org/apiv2/search/"
FREESOUND_MAX = 10.0  # seconds
FREESOUND_PER_UPLOADER = 8
# A sound counts as a gasp if its title says so and neither title nor tags suggest something else: "gasping" (for
# breath, after running) and the words below are other sounds. Titles are checked word by word.
GASP_TITLE = re.compile(r"gasp(?!ing)", re.I)
_OTHER_SOUND = (r"hiccup\w*|cough\w*|snor\w*|sneez\w*|laugh\w*|giggl\w*|scream\w*|shout\w*|yell\w*|cry|crying|sob\w*|weep\w*|moan\w*|"
                r"orgasm\w*|sex\w*|erotic\w*|music\w*|song\w*|melod\w*|loop\w*|riser\w*|zombie\w*|monster\w*|creature\w*|demon\w*|"
                r"ghost\w*|alien\w*|robot\w*|animal\w*|dog\w*|cat|cats|pig\w*|horse\w*|bird\w*|synth\w*")
NOT_A_GASP_TITLE = re.compile(r"\b(" + _OTHER_SOUND + r"|breath\w*|run|running|runner|drink\w*|gulp\w*|swallow\w*|glug\w*|wheez\w*|"
                              r"chok\w*|asthma\w*|sniff\w*|yawn\w*|sigh\w*|singing|sing|singer|heart\w*)\b", re.I)
NOT_A_GASP_TAG = re.compile(r"\b(" + _OTHER_SOUND + r"|running|choking|wheeze|wheezing|asthma)\b", re.I)
VOCALSOUND_URL = "https://www.dropbox.com/s/c5ace70qh1vbyzb/vs_release_16k.zip?dl=1"
# Dropbox switches the authors' links off for a while when too many people use them. This is another user's copy of
# the authors' 44.1 kHz archive (as large as the authors say theirs is), pinned by revision and SHA-256.
VOCALSOUND_COPY = {
    "url": "https://huggingface.co/datasets/YuxinXie/VocalSound/resolve/dad0fcfa060d5291948f23fad33117068b28e121/vs_release_44k.zip",
    "sha256": "1930a8aecbf9904ce303e5ff79d9f253b56cb46ba3f499a75d0090500f844d49", "bytes": 4_791_672_986}
VOCALSOUND_NAME = re.compile(r"^([fm]\d{4})_(\d+)_([a-z]+)$")
# VocalSound kinds: "other" ones are not a reaction; a sigh is left out of gasp (it may sound like one).
VOCALSOUND_OTHER = ("cough", "sneeze", "sniff", "throatclearing")
VOCALSOUND_SIGH = "sigh"
VOCALSOUND_PER_KIND = 300
ZEROTH_REPO = "https://huggingface.co/datasets/kresnik/zeroth_korean/resolve/main/data/"
ZEROTH_FILES = ("test-00000-of-00001.parquet", "train-00000-of-00006.parquet")
ZEROTH_PER_SPEAKER, ZEROTH_MAX = 30, 600


# ---- windows and training audio ----------------------------------------------------------------

def windows(x: np.ndarray) -> np.ndarray:
    """The 0.975 s windows (every 0.48 s) of ``x``, the last padded with silence: float32 [n, 15600]."""
    count = 1 if len(x) <= WINDOW else math.ceil((len(x) - WINDOW) / HOP) + 1
    padded = np.zeros((count - 1) * HOP + WINDOW, np.float32)
    padded[:len(x)] = x
    return np.stack([padded[i * HOP:i * HOP + WINDOW] for i in range(count)])


def example(clip: np.ndarray, rng: np.random.Generator | None, backgrounds: list[np.ndarray] = (), korean: list[np.ndarray] = (),
            mix_p: float = 0.0, crop: int = CROP) -> np.ndarray:
    """One training sound as float32 in [-1, 1]: a random piece of a long clip; a short clip starts at a random
    point of the window grid (so a sound falls in a window at different times); over a random background with
    probability ``mix_p``, at +10 or 0 dB; a random loudness. With no ``rng`` (validation) the start as it is."""
    if rng is None:
        return np.clip(clip[:crop].astype(np.float32), -32768, 32767) / 32768
    if len(clip) > crop:
        start = int(rng.integers(0, len(clip) - crop + 1))
        clip = clip[start:start + crop]
    else:
        clip = np.concatenate([np.zeros(int(rng.integers(0, HOP)), clip.dtype), clip])
    pool = korean if len(korean) and (not len(backgrounds) or rng.random() < KOREAN_SHARE) else backgrounds
    x = clip.astype(np.float32)
    if len(pool) and rng.random() < mix_p:
        x = ft.mix(clip, pool[int(rng.integers(len(pool)))], float(rng.choice(em11.SNRS)))
    gain = 10 ** (float(rng.uniform(-GAIN_DB, GAIN_DB)) / 20)
    return np.clip(x * gain, -32768, 32767).astype(np.float32) / 32768


def loss_weights(y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The weight of a positive per reaction: sqrt(negatives / positives), 1 to pos_weight_max, counting only the
    clips that say something about that reaction (``mask``)."""
    known = mask.sum(axis=0)
    pos = (y * mask).sum(axis=0)
    return np.clip(np.sqrt((known - pos) / np.maximum(pos, 1)), 1.0, HYPER["pos_weight_max"]).astype(np.float32)


# ---- the added clips ------------------------------------------------------------------------------

def freesound_reason(sound: dict, taken: set[str], eval_names: set[str]) -> str | None:
    """Why a Freesound result is not used, or None. ``taken``: FSD50K ids (every clip of it), as Freesound ids."""
    tags = " ".join(sound.get("tags") or [])
    if str(sound["id"]) in taken:
        return "in FSD50K"
    if sound["username"].strip().lower() in eval_names:
        return "by an FSD50K eval uploader"
    licence = str(sound.get("license") or "").lower()
    if "nc" in re.split(r"[^a-z]+", licence) or "noncommercial" in licence.replace(" ", "") or "sampling" in licence:
        return "licence not free"
    if not any(x in licence for x in ("zero", "commons 0", "cc0", "publicdomain", "attribution", "/by/")):
        return "licence unknown"
    if not GASP_TITLE.search(sound["name"]):
        return "no gasp in the title"
    title = re.sub(r"[_\-]+", " ", sound["name"])
    if NOT_A_GASP_TITLE.search(title) or NOT_A_GASP_TAG.search(tags):
        return "another sound in the title or tags"
    if not 0.3 <= float(sound.get("duration") or 0) <= FREESOUND_MAX:
        return "too short or too long"
    return None


def choose_freesound(sounds: list[dict], taken: set[str], eval_names: set[str], numbers: dict[str, int], seed: int = core.SEED) -> tuple[list[dict], Counter]:
    """The sounds that are used (in a fixed random order, at most FREESOUND_PER_UPLOADER per uploader), each with
    its uploader's number in FSD50K's dev set (None when not in it), and why the others are not."""
    dropped: Counter = Counter()
    kept, per = [], Counter()
    order = sorted({s["id"]: s for s in sounds}.values(), key=lambda s: int(s["id"]))
    random.Random(f"{seed}-freesound").shuffle(order)
    for s in order:
        reason = freesound_reason(s, taken, eval_names)
        if reason is None and per[s["username"]] >= FREESOUND_PER_UPLOADER:
            reason = "more than 8 by one uploader"
        if reason:
            dropped[reason] += 1
            continue
        per[s["username"]] += 1
        kept.append({**s, "uploader": numbers.get(s["username"].strip().lower())})
    return kept, dropped


def choose_vocalsound(names: list[str], train: set[str], per_kind: int = VOCALSOUND_PER_KIND, seed: int = core.SEED) -> dict[str, str]:
    """Clip name -> kind: ``per_kind`` of each kind, from as many speakers as there are (a speaker gives a second
    clip of a kind only once every speaker gave one). ``train``: the names of the train split (empty: every name)."""
    by_kind: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for n in sorted(set(names)):
        m = VOCALSOUND_NAME.match(n)
        if m and m.group(3) in (*VOCALSOUND_OTHER, VOCALSOUND_SIGH) and (not train or n in train):
            by_kind[m.group(3)][m.group(1)].append(n)
    rnd = random.Random(f"{seed}-vocalsound")
    out = {}
    for kind in (*VOCALSOUND_OTHER, VOCALSOUND_SIGH):
        speakers = sorted(by_kind[kind])
        rnd.shuffle(speakers)
        left = {s: by_kind[kind][s][:] for s in speakers}
        for s in speakers:
            rnd.shuffle(left[s])
        taken = 0
        while taken < per_kind and left:
            for s in list(left):
                if taken == per_kind:
                    break
                out[left[s].pop()] = kind
                taken += 1
                if not left[s]:
                    del left[s]
    return out


def _get(url: str, headers: dict | None = None, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "encore-eval/1", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fetch(url: str, dest: Path, max_bytes: int, sha256: str | None = None) -> Path:
    """A large file, kept from an earlier ``added`` run in the same --tmp (with --keep-downloads) or downloaded."""
    import em11_compare_data as dl

    return dest if dest.exists() else dl.download(url, dest, max_bytes=max_bytes, sha256=sha256)


def freesound_search(key: str, get=_get, pause: float = 1.0) -> list[dict]:
    """Every Freesound sound of up to 10 s that matches "gasp", with its licence, uploader and preview links.
    At most 60 requests a minute; a page that fails (too many requests, a server error, a lost connection) is asked again."""
    fields = "id,name,tags,username,license,duration,previews,url"
    params = {"query": "gasp", "filter": f"duration:[0.3 TO {FREESOUND_MAX:g}]", "fields": fields, "page_size": 150}
    url, out = f"{FREESOUND_API}?{urllib.parse.urlencode(params)}", []
    while url:
        for attempt in range(5):
            try:
                page = json.loads(get(url, {"Authorization": f"Token {key}"}))
                break
            except urllib.error.HTTPError as e:
                if e.code == 401:
                    raise RuntimeError("Freesound refused the key (FREESOUND_KEY)") from e
                if (e.code != 429 and e.code < 500) or attempt == 4:
                    raise
                time.sleep(30)
            except (OSError, http.client.HTTPException, ValueError):  # no connection, or half a page
                if attempt == 4:
                    raise
                time.sleep(10)
        out += page["results"]
        url = (page.get("next") or "").replace("http://", "https://", 1) or None  # the key must not go over plain HTTP
        if url and not url.startswith(FREESOUND_API):
            raise RuntimeError("Freesound's next page is not on its API")  # nor to another site
        time.sleep(pause)
    return out


def fsd_reference(args, tmp: Path) -> tuple[set[str], set[str], dict[str, int]]:
    """Every FSD50K clip id (dev and eval), who uploaded an eval clip (lower case), and the number each dev
    uploader (lower case) has in em11_finetune.uploaders, from FSD50K's label and metadata files (checked against their MD5)."""
    import em11_compare_data as dl

    labels = args.labels.expanduser() if args.labels else dl.ground_truth(tmp / "labels")
    ids = set(em11.read_labels(labels / "dev.csv")) | set(em11.read_labels(labels / "eval.csv"))
    zpath = args.zip or ft.metadata_zip(tmp / "FSD50K.metadata.zip")
    if hashlib.md5(zpath.read_bytes()).hexdigest() != ft.METADATA["md5"]:
        raise RuntimeError(f"{zpath.name}: wrong MD5")
    with zipfile.ZipFile(zpath) as z:
        def info(part: str) -> dict:
            return json.loads(z.read(next(n for n in z.namelist() if n.split("/")[-1] == f"{part}_clips_info_FSD50K.json"
                                          and not n.startswith("__MACOSX"))))
        dev = {(c.get("uploader") or "").strip() for c in info("dev").values()} - {""}
        ev = {(c.get("uploader") or "").strip().lower() for c in info("eval").values()} - {""}
    return ids, ev, {name.lower(): i for i, name in enumerate(sorted(dev))}


def fetch_freesound(args, tmp: Path, out: Path, key: str, get=_get) -> tuple[dict, dict, dict]:
    """(files, stats, credits): Freesound's previews, converted to 16 kHz (out/16k/freesound/ID.wav)."""
    import em11_compare_data as dl

    ids, eval_names, numbers = fsd_reference(args, tmp)
    sounds = freesound_search(key, get)
    chosen, dropped = choose_freesound(sounds, ids, eval_names, numbers)
    if args.limit:
        chosen = chosen[:args.limit]
    files, failed, credits = {}, {}, {}
    for s in chosen:
        k = f"freesound/{s['id']}"
        try:
            raw = dl.download(s["previews"]["preview-hq-mp3"], tmp / "freesound" / f"{s['id']}.mp3", max_bytes=20_000_000)
            dst = out / "16k" / f"{k}.wav"
            em11.to_16k(raw, dst)
            files[k] = {"kind": "gasp", "uploader": s["uploader"], "samples": dl.frames(dst), "sha256_16k": core.sha256_file(dst)}
            credits[k] = {"name": s["name"], "author": s["username"], "license": s["license"], "url": s.get("url")}
            raw.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - one bad clip is reported, not fatal
            failed[k] = f"{type(exc).__name__}: {exc}"
    stats = {"found": len(sounds), "used": len(files), "uploaders": len({c["author"] for c in credits.values()}),
             "dropped": dict(dropped), "failed": failed}
    return files, stats, credits


def vocalsound_archive(tmp: Path) -> tuple[Path, str, str]:
    """(archive, SHA-256, where it is from): the authors' 16 kHz one, or the copy where Dropbox does not give it. One
    kept from an earlier run in the same --tmp is used again, so a preflight and the full run use the same."""
    own, copy = tmp / "vocalsound_16k.zip", tmp / "vocalsound_44k.zip"
    why = "kept from an earlier run"
    if own.exists() or not copy.exists():
        try:
            _fetch(VOCALSOUND_URL, own, 3_000_000_000)
            if not zipfile.is_zipfile(own):
                raise RuntimeError("the download is not a zip file (the link may be switched off)")
            return own, core.sha256_file(own), "the authors' 16 kHz archive"
        except Exception as exc:  # noqa: BLE001 - the copy is tried, and the reason kept
            own.unlink(missing_ok=True)
            why = f"the authors' link: {type(exc).__name__}: {exc}"
            print(f"vocalsound: {why}; trying the copy", flush=True)
    try:
        _fetch(VOCALSOUND_COPY["url"], copy, VOCALSOUND_COPY["bytes"] + 1000, VOCALSOUND_COPY["sha256"])
    except Exception as exc:
        raise RuntimeError(f"VocalSound: {why}; the copy: {type(exc).__name__}: {exc}") from exc
    digest = core.sha256_file(copy)
    if digest != VOCALSOUND_COPY["sha256"]:
        copy.unlink()
        raise RuntimeError(f"VocalSound: {why}; the copy: SHA-256 {digest}, expected {VOCALSOUND_COPY['sha256']}")
    return copy, digest, f"a copy of the authors' 44.1 kHz archive ({why})"


def fetch_vocalsound(args, tmp: Path, out: Path) -> tuple[dict, dict]:
    """(files, stats): the chosen VocalSound clips (vocalsound_archive)."""
    import em11_compare_data as dl

    zpath, digest, source = vocalsound_archive(tmp)
    files, failed = {}, {}
    with zipfile.ZipFile(zpath) as z:
        members = {n.split("/")[-1].removesuffix(".wav"): n for n in z.namelist() if n.lower().endswith(".wav")}
        train: set[str] = set()
        for n in z.namelist():
            if n.endswith("datafiles/tr.json"):
                train = set(re.findall(r"[fm]\d{4}_\d+_[a-z]+", z.read(n).decode(errors="replace")))
        chosen = choose_vocalsound(list(members), train, args.limit or VOCALSOUND_PER_KIND)
        for name, kind in sorted(chosen.items()):
            k = f"vocalsound/{name}"
            try:
                raw = tmp / "vocalsound" / f"{name}.wav"
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_bytes(z.read(members[name]))
                dst = out / "16k" / f"{k}.wav"
                em11.to_16k(raw, dst)
                files[k] = {"kind": kind, "uploader": None, "samples": dl.frames(dst), "sha256_16k": core.sha256_file(dst)}
                raw.unlink()
            except Exception as exc:  # noqa: BLE001
                failed[k] = f"{type(exc).__name__}: {exc}"
    stats = {"archive": source, "zip_sha256": digest, "split": "train" if train else "every speaker (no train list found)",
             "used": dict(Counter(v["kind"] for v in files.values())), "failed": failed}
    if not args.keep_downloads:
        zpath.unlink()
    return files, stats


def fetch_zeroth(args, tmp: Path, out: Path) -> tuple[dict, dict]:
    """(files, stats): a few hundred utterances of Korean speech, as backgrounds (not training clips themselves)."""
    import em11_compare_data as dl
    import pyarrow.parquet as pq

    per_speaker, files, failed, sums = Counter(), {}, {}, {}
    for name in ZEROTH_FILES[:1] if args.limit else ZEROTH_FILES:
        path = _fetch(ZEROTH_REPO + name, tmp / name, 700_000_000)
        sums[name] = core.sha256_file(path)
        for part in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["id", "speaker_id", "audio"]):
            for row in part.to_pylist():
                spk = str(row["speaker_id"])
                if per_speaker[spk] >= ZEROTH_PER_SPEAKER or len(files) >= (args.limit or ZEROTH_MAX):
                    continue
                k = f"zeroth/{row['id']}"
                try:
                    raw = tmp / "zeroth" / f"{row['id']}.flac"
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    raw.write_bytes(row["audio"]["bytes"])
                    dst = out / "16k" / f"{k}.wav"
                    em11.to_16k(raw, dst)
                    files[k] = {"kind": "background", "uploader": None, "samples": dl.frames(dst), "sha256_16k": core.sha256_file(dst)}
                    per_speaker[spk] += 1
                    raw.unlink()
                except Exception as exc:  # noqa: BLE001
                    failed[k] = f"{type(exc).__name__}: {exc}"
        if not args.keep_downloads:
            path.unlink()
        if len(files) >= (args.limit or ZEROTH_MAX):
            break
    return files, {"files": sums, "used": len(files), "speakers": len(per_speaker), "failed": failed}


def added(args) -> dict:
    """The added training clips, each source on its own: a source that fails (no Freesound key, a link that
    changed) is recorded with its reason, and training goes on without it."""
    started, out, tmp = time.time(), Path(args.out), Path(args.tmp) if args.tmp else Path(args.out).parent / "em11-added-tmp"
    out.mkdir(parents=True, exist_ok=True)
    key = os.environ.get(args.key_env, "").strip()
    result = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sources": {}, "files": {}, "credits": {}, "failed": {}}
    for source in [s for s in args.sources.split(",") if s]:
        try:
            if source == "freesound":
                if not key:
                    raise RuntimeError(f"no Freesound key ({args.key_env} is not set)")
                files, stats, credits = fetch_freesound(args, tmp, out, key)
                result["credits"] |= credits
            elif source == "vocalsound":
                files, stats = fetch_vocalsound(args, tmp, out)
            else:
                files, stats = fetch_zeroth(args, tmp, out)
            if not files:
                raise RuntimeError(f"no clip could be used: {json.dumps(stats)[:500]}")
            result["files"] |= files
            result["sources"][source] = stats
        except Exception as exc:  # noqa: BLE001 - recorded; the others still count
            result["failed"][source] = f"{type(exc).__name__}: {exc}"
            print(f"{source}: FAILED {result['failed'][source]}", flush=True)
            continue
        print(f"{source}: {len(files)} clips", flush=True)
    result["seconds"] = round(time.time() - started)
    (out / "manifest.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("sources", "failed", "seconds")}))
    return result


# ---- what trains ------------------------------------------------------------------------------------

def added_clips(folder: Path | None, held_out: set[int]):
    """The added clips as (path under folder, target, mask) and the Korean backgrounds' paths. A gasp by one of the
    ``held_out`` uploaders is left out; a sigh is masked out of gasp (it may sound like one)."""
    items, korean, info = [], [], None
    if folder and (Path(folder) / "manifest.json").exists():
        m = json.loads((Path(folder) / "manifest.json").read_text())
        left_out = 0
        gasp = core.REACTIONS.index("gasp")
        for k in sorted(m["files"]):
            rec = m["files"][k]
            path = Path(folder) / "16k" / f"{k}.wav"
            if rec["kind"] == "background":
                korean.append(path)
                continue
            if rec["uploader"] is not None and rec["uploader"] in held_out:
                left_out += 1
                continue
            y, mask = np.zeros(len(core.REACTIONS), np.float32), np.ones(len(core.REACTIONS), np.float32)
            if rec["kind"] == "gasp":
                y[gasp] = 1
            elif rec["kind"] == VOCALSOUND_SIGH:
                mask[gasp] = 0
            items.append((path, y, mask))
        info = {"created": m["created"], "sources": m["sources"], "failed": m["failed"], "left_out": left_out,
                "clips": len(items), "backgrounds": len(korean), "credits": m["credits"]}
    return items, korean, info


def lora_layers(torch):
    """A Linear's frozen weights plus a trainable low-rank change (b @ a): out x rank, rank x in."""
    nn, F = torch.nn, torch.nn.functional

    class LoRA(nn.Module):
        def __init__(self, base, rank: int, scale: float, dropout: float):
            super().__init__()
            self.base, self.scale, self.drop = base, scale, nn.Dropout(dropout)
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.a = nn.Parameter(torch.empty(rank, base.in_features))
            self.b = nn.Parameter(torch.zeros(base.out_features, rank))
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

        def forward(self, x):
            return self.base(x) + F.linear(F.linear(self.drop(x), self.a), self.b) * self.scale

    return LoRA


def set_head(model, torch, weight, bias):
    """The output layer: one row per reaction. ``weight`` [6, hidden], ``bias`` [6]."""
    head = torch.nn.Linear(weight.shape[1], weight.shape[0])
    with torch.no_grad():
        head.weight.copy_(weight)
        head.bias.copy_(bias)
    model.classifier.dense = head
    model.config.num_labels = weight.shape[0]
    return head


def start_head(model, torch, labels: list[str]):
    """The published AST's own weights of each reaction's START_CLASS, as the new output layer's rows."""
    old = model.classifier.dense
    rows = [labels.index(START_CLASS[r]) for r in core.REACTIONS]
    return set_head(model, torch, old.weight.data[rows].clone(), old.bias.data[rows].clone())


def add_lora(model, torch, rank: int = LORA_RANK, scale: float = LORA_SCALE, dropout: float = HYPER["dropout"]) -> dict:
    """Freeze the model; wrap the query and value layers of every transformer layer. Returns name -> LoRA module."""
    for p in model.parameters():
        p.requires_grad_(False)
    LoRA, out = lora_layers(torch), {}
    for i, layer in enumerate(model.audio_spectrogram_transformer.encoder.layer):
        attn = layer.attention.attention
        for name in ("query", "value"):
            wrapped = LoRA(getattr(attn, name), rank, scale, dropout)
            setattr(attn, name, wrapped)
            out[f"layer{i}.{name}"] = wrapped
    return out


def adapter_tensors(loras: dict, head) -> dict:
    out = {}
    for name, mod in loras.items():
        out[f"{name}.a"], out[f"{name}.b"] = mod.a.detach().cpu().clone(), mod.b.detach().cpu().clone()
    out["head.weight"], out["head.bias"] = head.weight.detach().cpu().clone(), head.bias.detach().cpu().clone()
    return out


def apply_adapter(model, torch, path: Path) -> dict:
    """Merge a saved adapter into the AST model (no change at run time) and set its output layer. Returns its metadata."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta, t = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    scale = float(meta["scale"])
    layers = model.audio_spectrogram_transformer.encoder.layer
    with torch.no_grad():
        for i, layer in enumerate(layers):
            attn = layer.attention.attention
            for name in ("query", "value"):
                lin = getattr(attn, name)
                delta = scale * (t[f"layer{i}.{name}.b"] @ t[f"layer{i}.{name}.a"])
                lin.weight += delta.to(lin.weight)
    set_head(model, torch, t["head.weight"], t["head.bias"])
    return meta


def train(args) -> dict:
    """LoRA adapters and a new output layer, trained on every fold but ``--fold`` (and the extra and added clips).
    The epoch with the best mean AP on the inner-validation clips (FSD50K, none of them added) is kept."""
    import em11_compare_models as models
    import torch
    import transformers
    from torch.nn import functional as F
    from transformers import ASTFeatureExtractor

    started = time.time()
    torch.manual_seed(core.SEED)
    device = torch.device(args.device)
    data, manifest = Path(args.data), json.loads((Path(args.data) / "manifest.json").read_text())
    selection = core.chosen(manifest, None, args.selection)
    uploader = ft.read_uploaders(args.uploaders)
    assigned = ft.fold_of(selection, uploader, args.folds)
    keys, strata, ys, roots, extra_info = ft.training_clips(selection, manifest, assigned, uploader, args.fold, data, args.extra)
    waves = [em11.read_pcm(r / "16k" / f"{k}.wav") for k, r in zip(keys, roots)]
    y = np.stack(ys)
    mask = np.ones_like(y)
    train_i, val_i = ft.split_training([(s, uploader[k.split("/")[1]]) for s, k in zip(strata, keys)], args.val_every)
    held_out = ft.held_out_uploaders(assigned, uploader, args.fold) | {uploader[keys[i].split("/")[1]] for i in val_i}
    val_i = val_i[:args.limit_val] if args.limit_val else val_i
    added_items, korean_paths, added_info = added_clips(args.added, held_out)
    for path, ya, ma in added_items:
        waves.append(em11.read_pcm(path))
        y, mask = np.vstack([y, ya[None]]), np.vstack([mask, ma[None]])
        train_i.append(len(waves) - 1)
    korean = [em11.read_pcm(p) for p in korean_paths]
    backgrounds = [waves[i] for i in train_i if i < len(strata) and strata[i] in ("speech", "music")]
    epochs = args.epochs or HYPER["epochs"]
    batch = args.batch or HYPER["batch"]
    pos_weight = loss_weights(y[train_i], mask[train_i])
    positives = dict(zip(core.REACTIONS, (y[train_i] * mask[train_i]).sum(axis=0).astype(int).tolist()))
    print(json.dumps({"fold": args.fold, "train": len(train_i), "val": len(val_i), "epochs": epochs, "backgrounds": len(backgrounds),
                      "korean": len(korean), "positives": positives, "extra": extra_info,
                      "added": added_info and {k: v for k, v in added_info.items() if k != "credits"}}), flush=True)

    model, labels, digest = models.load_ast(args.weights, torch, FRAMES)
    head = start_head(model, torch, labels)
    loras = add_lora(model, torch)
    for p in (head.weight, head.bias):
        p.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_lora = sum(m.a.numel() + m.b.numel() for m in loras.values())
    n_head = head.weight.numel() + head.bias.numel()
    want = sum(2 * 2 * 768 * LORA_RANK for _ in range(len(loras) // 2))
    if n_lora != want or sum(p.numel() for p in trainable) != n_lora + n_head:
        raise SystemExit(f"LoRA parameters {n_lora}, expected {want} (the AST layers changed)")
    model = model.to(device)
    features = ASTFeatureExtractor.from_pretrained(args.weights, max_length=FRAMES)
    opt = torch.optim.AdamW([{"params": [m.a for m in loras.values()] + [m.b for m in loras.values()], "lr": HYPER["lr_lora"]},
                             {"params": [head.weight, head.bias], "lr": HYPER["lr_head"], "weight_decay": 0.0}],
                            weight_decay=HYPER["weight_decay"])
    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)

    class Clips(torch.utils.data.Dataset):
        def __init__(self, idx, epoch=None):
            self.idx, self.epoch = idx, epoch

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, n):
            i = int(self.idx[n])
            if self.epoch is None:
                x = example(waves[i], None, crop=VAL_MAX)
            else:
                rng = np.random.default_rng([core.SEED, self.epoch, i])
                x = example(waves[i], rng, backgrounds, korean, HYPER["mix"])
            w = windows(x)
            f = features(list(w), sampling_rate=RATE, return_tensors="np")["input_values"].astype(np.float32)
            return f, y[i], mask[i]

    def collate(items):
        counts = [len(f) for f, _, _ in items]
        return (torch.from_numpy(np.concatenate([f for f, _, _ in items])), counts,
                torch.from_numpy(np.stack([a for _, a, _ in items])), torch.from_numpy(np.stack([m for _, _, m in items])))

    def loader(idx, epoch=None):
        return torch.utils.data.DataLoader(Clips(idx, epoch), batch_size=batch, shuffle=False, collate_fn=collate,
                                           num_workers=args.workers, pin_memory=cuda)

    def clip_logits(x, counts):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cuda):
            z = model(x).logits
        return torch.stack([w.max(dim=0).values for w in z.float().split(counts)])

    @torch.no_grad()
    def evaluate():
        if not val_i:
            return 0.0, {}
        model.eval()
        scores = []
        for x, counts, _, _ in loader(val_i):
            scores.append(torch.sigmoid(clip_logits(x.to(device, non_blocking=True), counts)).cpu().numpy())
        return ft.mean_ap(y[val_i], np.concatenate(scores))

    pw = torch.tensor(pos_weight, device=device)
    steps = max(1, math.ceil(len(train_i) / batch) * epochs)
    warm = max(1, int(HYPER["warmup"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    score, aps = evaluate()
    history = [{"epoch": 0, "val_map": round(score, 4), "val_ap": aps}]
    print(json.dumps(history[-1]), flush=True)
    best = {"epoch": 0, "val_map": score, "tensors": adapter_tensors(loras, head)}
    for epoch in range(1, epochs + 1):
        t, losses = time.time(), []
        model.train()
        order = np.random.default_rng([core.SEED, 7, epoch]).permutation(train_i)
        for x, counts, yb, mb in loader(order, epoch):
            x, yb, mb = (v.to(device, non_blocking=True) for v in (x, yb, mb))
            opt.zero_grad(set_to_none=True)
            z = clip_logits(x, counts)
            loss = (F.binary_cross_entropy_with_logits(z, yb, pos_weight=pw, reduction="none") * mb).mean()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        score, aps = evaluate()
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "val_map": round(score, 4), "val_ap": aps,
                        "seconds": round(time.time() - t)})
        print(json.dumps(history[-1]), flush=True)
        if score > best["val_map"] or not val_i:
            best = {"epoch": epoch, "val_map": score, "tensors": adapter_tensors(loras, head)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    for name, mod in loras.items():  # the kept epoch's weights back in the model
        mod.a.data.copy_(best["tensors"][f"{name}.a"].to(mod.a))
        mod.b.data.copy_(best["tensors"][f"{name}.b"].to(mod.b))
    head.weight.data.copy_(best["tensors"]["head.weight"].to(head.weight))
    head.bias.data.copy_(best["tensors"]["head.bias"].to(head.bias))

    part = out.with_name(out.stem + ".part.safetensors")  # renamed last: a weights file always has its .json
    save_file(best["tensors"], str(part), metadata={"scale": str(LORA_SCALE), "rank": str(LORA_RANK), "frames": str(FRAMES),
                                                    "base": core.PINS["ast"]["sha256"]})
    probe = loader([int(i) for i in train_i[:4]])  # the saved file, merged and loaded fresh, must give the model's own scores
    x = next(iter(probe))[0]
    model.eval()
    with torch.no_grad():
        mine = model.float()(x.to(device)).logits.cpu()
    fresh, _, _ = models.load_ast(args.weights, torch, FRAMES)
    apply_adapter(fresh, torch, part)
    fresh = fresh.eval()
    with torch.no_grad():
        theirs = fresh(x).logits
    diff = float((mine - theirs).abs().max())
    if not diff < 1e-2:
        raise SystemExit(f"the saved adapters give other scores than the model ({diff})")
    meta = {"variant": "ast-lora", "fold": args.fold, "folds": args.folds, "best_epoch": best["epoch"],
            "best_val_map": round(best["val_map"], 4), "folds_sha256": hashlib.sha256(ft.folds_text(assigned).encode()).hexdigest(),
            "history": history, "train_clips": len(train_i), "val_clips": len(val_i), "train_positives": positives,
            "pos_weight": pos_weight.round(3).tolist(), "hyper": HYPER, "trainable": n_lora + n_head, "extra": extra_info,
            "added": added_info, "data_created": manifest["created"], "selection": str(args.selection) if args.selection else None,
            "base_weights_sha256": digest, "weights_sha256": core.sha256_file(part), "saved_max_abs": diff, "commit": core.code_commit(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name(device) if cuda else None, "seconds": round(time.time() - started)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    part.replace(out)
    print(json.dumps({k: meta[k] for k in ("fold", "best_epoch", "best_val_map", "seconds")}))
    return meta


# ---- command line -----------------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("added", help="fetch the added training clips (Freesound, VocalSound, Zeroth)")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--tmp", type=Path)
    a.add_argument("--sources", default=",".join(SOURCES))
    a.add_argument("--key-env", default="FREESOUND_KEY", help="the environment variable with the Freesound API key")
    a.add_argument("--labels", type=Path, help="folder with dev.csv and eval.csv (default: download from Zenodo)")
    a.add_argument("--zip", type=Path, help="FSD50K.metadata.zip (default: download from Zenodo)")
    a.add_argument("--limit", type=int, help="a few clips per source only (preflight)")
    a.add_argument("--keep-downloads", action="store_true")
    t = sub.add_parser("train", help="train the LoRA adapters and the new output layer")
    t.add_argument("--data", type=Path, required=True, help="notebook 1's prepared data")
    t.add_argument("--weights", type=Path, required=True, help="the AST snapshot folder")
    t.add_argument("--uploaders", type=Path, required=True, help="the file em11_finetune.py uploaders wrote")
    t.add_argument("--fold", type=int, required=True, help="the fold this model does not train on")
    t.add_argument("--folds", type=int, default=ft.FOLDS)
    t.add_argument("--out", type=Path, required=True, help="the adapters (.safetensors); its .json is written beside it")
    t.add_argument("--extra", type=Path, help="the folder em11_finetune.py extra wrote")
    t.add_argument("--added", type=Path, help="the folder added wrote")
    t.add_argument("--device", default="cuda:0")
    t.add_argument("--epochs", type=int, help=f"default {HYPER['epochs']}")
    t.add_argument("--batch", type=int, help=f"default {HYPER['batch']}")
    t.add_argument("--workers", type=int, default=3, help="processes that make the AST features")
    t.add_argument("--selection", type=Path, help="a selection file (preflight)")
    t.add_argument("--val-every", type=int, default=HYPER["val_every"])
    t.add_argument("--limit-val", type=int, help="score at most this many validation clips (preflight)")
    return ap


COMMANDS = {"added": added, "train": train}


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.cmd == "train" and not 0 <= args.fold < args.folds:
        raise SystemExit(f"--fold {args.fold}: use 0..{args.folds - 1}")
    COMMANDS[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
