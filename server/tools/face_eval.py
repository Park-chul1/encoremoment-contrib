#!/usr/bin/env python3
"""Face models, the test: per clip or picture, what a model's scores would have shown the server.

docs/face-models.md explains it. A clip counts as the server would see it: the strongest face of each frame, the
highest frame of the clip; a frame without a face is 0, so a face the finder misses is a miss of the model. The
level of each score is chosen on validation people only, by the rule of the audio models: of the levels that open
at most MAX_FALSE of every other group, the one that finds the most.

    analyze  compare the items files of several models; write report.md and report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import face_data as fd

MAX_FALSE = 0.10  # of every other group, as for the audio models
LEVELS = np.round(np.arange(1, 200) / 200, 3)
NEVER = 1.01
SMILE_NOW = 0.20  # the smile level the server uses today
TODAY, LATEST = "today", "today at 0.20"
CLIPS = tuple(fd.CONDITIONS)
CONDS = (*CLIPS, "still")


class Items:
    """Held-out clips and pictures, one row per item and condition, and which row each face belongs to."""

    def __init__(self, index: dict, of: np.ndarray, manifest: dict, splits=("val", "test")):
        self.digest, self.rows, at, row_of = manifest["digest"], [], {}, np.full(len(index["renders"]), -1)
        for r, render in enumerate(index["renders"]):
            item = manifest["items"][render["item"]]
            if item["split"] not in splits:
                continue
            key = render["item"], render["cond"]
            if key not in at:
                at[key] = len(self.rows)
                self.rows.append({"key": item["key"], "cond": render["cond"], "split": item["split"], "src": item["src"], "group": item["group"],
                                  "y": label(item), "strong": bool(item.get("strong")), "frames": 0, "found": 0})
            row = row_of[r] = at[key]
            self.rows[row]["frames"] += 1
            self.rows[row]["found"] += render["found"] > 0
        self.face_row = row_of[of]

    def scores(self, s: np.ndarray) -> np.ndarray:
        """Per row the highest score of its faces; 0 where none was found."""
        out, held = np.zeros((len(self.rows), len(fd.OUTPUTS))), self.face_row >= 0
        np.maximum.at(out, self.face_row[held], np.asarray(s, float)[held])
        return out

    def mean_ap(self, s: np.ndarray) -> float:
        """Mean average precision over the sources and outputs: what picks the epoch (on validation items)."""
        got = self.scores(s)
        values = [v for rows in _by_source(self.rows).values() for j in range(len(fd.OUTPUTS)) if (v := ap(self.rows, got, rows, j)) is not None]
        return float(np.mean(values)) if values else 0.0


def label(item: dict) -> list[int | None]:
    """1, 0 or None (unknown, or the taggers disagreed) per output."""
    return [None if v is None else 1 if v >= .5 else 0 if v <= .2 else None for v in item["y"]]


def _by_source(rows: list[dict]) -> dict[str, list[int]]:
    """Row numbers of the clips, of FER and of CelebA (RAVDESS and GRID together: GRID has no positive)."""
    out = defaultdict(list)
    for i, r in enumerate(rows):
        out["clips" if r["src"] in ("ravdess", "grid") else r["src"]].append(i)
    return out


def ap(rows, scores, which, j) -> float | None:
    from em11_compare_analysis import average_precision

    which = [i for i in which if rows[i]["y"][j] is not None]
    y = [rows[i]["y"][j] for i in which]
    return average_precision(y, scores[which, j]) if 0 < sum(y) < len(y) else None


def write_items(name: str, items: Items, scores: np.ndarray, out: Path, **about) -> dict:
    """One model's items file: the rows with its two scores."""
    got = items.scores(scores)
    result = {"name": name, "digest": items.digest, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **about,
              "rows": [r | {"s": [round(float(v), 5) for v in got[i]]} for i, r in enumerate(items.rows)]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result) + "\n")
    print(json.dumps({"name": name, "items": len(items.rows), "validation_map": round(val_map(result["rows"]), 4)}))
    return result


def val_map(rows: list[dict]) -> float:
    rows = [r for r in rows if r["split"] == "val"]
    scores = np.array([r["s"] for r in rows]).reshape(len(rows), -1)
    values = [v for which in _by_source(rows).values() for j in range(len(fd.OUTPUTS)) if (v := ap(rows, scores, which, j)) is not None]
    return float(np.mean(values)) if values else 0.0


# ---- levels and the test ------------------------------------------------------------------------------

def shares(rows: list[dict], j: int, level: float) -> dict:
    """At a level: the share found of each source's positives, and opened of each other group."""
    found, false = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["y"][j] is not None:
            (found[r["src"]] if r["y"][j] else false[r["group"]]).append(r["s"][j] >= level)
    part = lambda d: {g: {"k": int(sum(v)), "n": len(v), "share": round(sum(v) / len(v), 4)} for g, v in sorted(d.items())}  # noqa: E731
    found, false = part(found), part(false)
    return {"found": found, "false": false, "mean_found": round(float(np.mean([v["share"] for v in found.values()])), 4) if found else None,
            "worst_false": max((v["share"] for v in false.values()), default=0.0)}


def choose_level(rows: list[dict], j: int) -> dict:
    """The level for output ``j``, from validation rows; NEVER where no level keeps the false opens down."""
    best = None
    for level in LEVELS:
        got = shares(rows, j, level)
        if got["worst_false"] <= MAX_FALSE and got["mean_found"] is not None and (best is None or got["mean_found"] >= best[1]["mean_found"]):
            best = float(level), got  # of equals the highest: the fewest false opens
    if best is None or not best[1]["mean_found"]:
        return {"level": NEVER, "val": shares(rows, j, NEVER)}
    return {"level": best[0], "val": best[1]}


def faces_found(rows: list[dict]) -> float | None:
    frames = sum(r["frames"] for r in rows)
    return round(sum(r["found"] for r in rows) / frames, 4) if frames else None


def test_tables(rows: list[dict], levels: dict[str, float]) -> dict:
    """Per condition and output: what is found and what opens falsely on the test people, and the AP."""
    out = {}
    for cond in CONDS:
        part = [r for r in rows if r["cond"] == cond]
        scores = np.array([r["s"] for r in part]).reshape(len(part), -1)
        out[cond] = {"faces_found": faces_found(part)}
        for j, name in enumerate(fd.OUTPUTS):
            got = shares(part, j, levels[name])
            strong = [r["s"][j] >= levels[name] for r in part if r["strong"] and r["y"][j] == 1]
            got["strong"] = {"k": int(sum(strong)), "n": len(strong)}
            got["ap"] = {src: round(v, 4) for src, which in _by_source(part).items() if (v := ap(part, scores, which, j)) is not None}
            out[cond][name] = got
    return out


def paired(a: list[dict], b: list[dict], j: int, level_a: float, level_b: float, cond: str) -> dict:
    """The same test clips under two models: found of the positives (McNemar), false opens of the others."""
    from em11_compare_analysis import mcnemar

    rows_a, rows_b = ({r["key"]: r for r in rows if r["cond"] == cond} for rows in (a, b))
    if rows_a.keys() != rows_b.keys():
        raise SystemExit("the items files are not of the same clips")
    hit = lambda rows, level, want: [rows[k]["s"][j] >= level for k in sorted(rows) if rows[k]["y"][j] == want]  # noqa: E731
    found_a, found_b = hit(rows_a, level_a, 1), hit(rows_b, level_b, 1)
    false_a, false_b = hit(rows_a, level_a, 0), hit(rows_b, level_b, 0)
    return {"positives": len(found_a), "found_a": sum(found_a), "found_b": sum(found_b), **mcnemar(found_a, found_b),
            "negatives": len(false_a), "false_a": sum(false_a), "false_b": sum(false_b)}


def verdict(p: dict) -> bool:
    """The bar set before any result: significantly more laugh clips of the held-out actors, no more false opens."""
    return p["p"] < .05 and p["only_b"] > p["only_a"] and p["false_b"] <= p["false_a"]


def compare(files: list[dict], commit: str | None = None) -> dict:
    if len({f["digest"] for f in files}) > 1:
        raise SystemExit("the items files were made from different data: " + ", ".join(f"{f['name']} {f['digest'][:12]}" for f in files))
    if len({f["name"] for f in files}) < len(files):
        raise SystemExit("two items files have the same name")
    models = {}
    for f in files:
        val = [r for r in f["rows"] if r["split"] == "val"]
        chosen = {name: choose_level(val, j) for j, name in enumerate(fd.OUTPUTS)}
        models[f["name"]] = {"about": {k: v for k, v in f.items() if k not in ("rows", "name", "digest")}, "val_map": round(val_map(f["rows"]), 4),
                             "levels": {n: c["level"] for n, c in chosen.items()}, "val": {n: c["val"] for n, c in chosen.items()},
                             "rows": [r for r in f["rows"] if r["split"] == "test"]}
    if TODAY in models:
        base = models[TODAY]
        models[LATEST] = {**base, "levels": {**base["levels"], "laugh": SMILE_NOW}, "val": {}}
    for m in models.values():
        m["test"] = test_tables(m["rows"], m["levels"])
    pairs = {}
    for name, m in models.items():
        if name in (TODAY, LATEST) or TODAY not in models:
            continue
        pairs[name] = {f"{base}, {cond}": paired(models[base]["rows"], m["rows"], 0, models[base]["levels"]["laugh"], m["levels"]["laugh"], cond)
                       for base in (TODAY, LATEST) for cond in CLIPS}
        pairs[name]["passes"] = verdict(pairs[name][f"{TODAY}, near"])
    return {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": commit, "digest": files[0]["digest"],
            "models": {n: {k: v for k, v in m.items() if k != "rows"} for n, m in models.items()}, "against_today": pairs}


# ---- report ---------------------------------------------------------------------------------------

def pct(v) -> str:
    return "–" if v is None else f"{100 * v:.0f} %"


def _cell(found: dict, source: str) -> str:
    return f"{found[source]['k']}/{found[source]['n']} ({pct(found[source]['share'])})" if source in found else "–"


def report(result: dict, note: str = "") -> str:
    models = result["models"]
    lines = ["# Face models: test report", "", f"Made {result['created']}, code {result['commit'] or '?'}, data {result['digest'][:12]}. {note}".rstrip(), "",
             "Held-out people only: 8 RAVDESS actors, 4 GRID talkers, FER2013's PrivateTest and CelebA's test pictures, as 320x180 frames.",
             "A frame without a found face counts as nothing seen. Levels come from other people (validation). The people are acted or",
             "photographed, not an audience; face and sound together are not tested here.", ""]
    for name, p in result["against_today"].items():
        near = p[f"{TODAY}, near"]
        lines += [f"**{name}: {'passes' if p['passes'] else 'does not pass'} the bar** (laugh clips of the held-out actors, near, against today's smile at its own level: "
                  f"{near['found_b']}/{near['positives']} found against {near['found_a']}, p = {near['p']}; "
                  f"false opens {near['false_b']}/{near['negatives']} against {near['false_a']}).", ""]
    lines += ["## Levels", "", "| Model | laugh | startled | validation mAP |", "|---|---|---|---|"]
    lines += [f"| {n} | {_level(m['levels']['laugh'])} | {_level(m['levels']['startled'])} | {m['val_map']:.3f} |" for n, m in models.items()]
    if TODAY in models:
        lines += ["", f"`{TODAY}` is the smile score the server uses (its `startled` is a stand-in made from wide eyes, raised brows and an open mouth: "
                  f"the server reads no such score). `{LATEST}` is the same score at the server's present level."]
    for j, output in enumerate(fd.OUTPUTS):
        lines += ["", f"## `{output}`", "", "| Model | Condition | Face found | Clips found | of them strong | Worst group opened | AP clips |", "|---|---|---|---|---|---|---|"]
        for n, m in models.items():
            if n == LATEST and j == 1:
                continue
            for cond in CLIPS:
                t = m["test"][cond]
                got = t[output]
                worst = max(got["false"].items(), key=lambda kv: kv[1]["share"], default=(None, None))
                strong = f"{got['strong']['k']}/{got['strong']['n']}"
                opened = f"{worst[0]} {pct(worst[1]['share'])}" if worst[0] else "–"
                lines.append(f"| {n} | {cond} | {pct(t['faces_found'])} | {_cell(got['found'], 'ravdess')} | {strong} | {opened} | "
                             f"{_number(got['ap'].get('clips'))} |")
        stills = sorted({g for m in models.values() for g in m["test"]["still"][output]["false"]})
        lines += ["", "| Model (pictures) | Face found | FER found | CelebA found | " + " | ".join(stills) + " | AP FER | AP CelebA |",
                  "|---" * (6 + len(stills)) + "|"]
        for n, m in models.items():
            if n == LATEST and j == 1:
                continue
            t = m["test"]["still"]
            got = t[output]
            lines.append(f"| {n} | {pct(t['faces_found'])} | {_cell(got['found'], 'fer')} | {_cell(got['found'], 'celeba')} | "
                         + " | ".join(pct(got["false"][g]["share"]) if g in got["false"] else "–" for g in stills)
                         + f" | {_number(got['ap'].get('fer'))} | {_number(got['ap'].get('celeba'))} |")
    for name, p in result["against_today"].items():
        lines += ["", f"## `{name}` against today's smile, laugh clips", "", "| Against | Found | today | only new | only today | McNemar p | False opens | today |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {k} | {v['found_b']}/{v['positives']} | {v['found_a']} | {v['only_b']} | {v['only_a']} | {v['p']} | {v['false_b']}/{v['negatives']} | {v['false_a']} |"
                  for k, v in p.items() if k != "passes"]
    return "\n".join(lines) + "\n"


def _level(v: float) -> str:
    return "never" if v >= 1 else f"{v:.3f}"


def _number(v) -> str:
    return "–" if v is None else f"{v:.3f}"


def analyze(args) -> dict:
    result = compare([json.loads(Path(f).read_text()) for f in args.items], args.commit)
    for f in args.timing:
        result.setdefault("timing", {})[Path(f).stem] = json.loads(Path(f).read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    text = report(result, args.note)
    for name, t in result.get("timing", {}).items():
        text += f"\n## Timing: {name}\n\n```\n{json.dumps(t, indent=1)}\n```\n"
    (args.out / "report.md").write_text(text)
    print(json.dumps({n: {"levels": m["levels"], "val_map": m["val_map"]} for n, m in result["models"].items()}))
    return result


def parser() -> argparse.ArgumentParser:
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap_.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="compare models on the same held-out items")
    a.add_argument("--items", type=Path, action="append", required=True)
    a.add_argument("--timing", type=Path, action="append", default=[])
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--commit")
    a.add_argument("--note", default="")
    return ap_


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    analyze(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
