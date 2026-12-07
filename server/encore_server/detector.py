"""Reaction events from per-frame model scores (R2, R3, R10).

For each analysis frame the model gives a confidence per reaction class.
This module decides when a reaction starts, fires again and ends, and builds
the contract's ``event`` objects (contracts/README.md):

- **OPEN** when a class's confidence reaches its trigger level. With face
  rules (``fusion.TabRules``, used whenever the session has a face model),
  also when weaker sound and a matching face add up to ``equivalent_hops``
  within ``window_ms`` (1.44 s in 5 s; one hop for scream and gasp). A face
  never opens a reaction alone. The trigger time t0 is the frame's centre;
  the reaction interval starts at the frame's start.
- **UPDATE** on a re-fire: a new trigger at least ``refire_ms`` (2 s) after
  the previous one. The trigger is appended, which moves the clip's end to
  10 s after it (R10, ``clip_windows`` in the contract), so continuous
  laughter keeps extending the clip.
- **FINAL** once the reaction has stopped holding for a quiet time. Sound
  alone: confidence below the release level (``release_ratio``, 60 % of the
  trigger level, for hysteresis) for ``hangover_ms`` (1.5 s). With face
  rules: the reaction holds while its sound is at least half its strong
  level, or at least half its assisted level with the face at least half its
  level (``TabRules.holds``); FINAL after ``quiet_ms`` (3 s) without that.
  ``end_ms`` is the end of the last frame that held.

Confidence is the model's confidence for the class, not intensity (R3).
Intensity is how loud the reaction was against the room (``RoomBaseline``).
The thresholds are versioned configuration (``DetectorConfig.name``): first
guesses, to be tuned on recordings of real audiences.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Mapping

from .fusion import RollingFusion, TabRules

REACTIONS = ("laughter", "scream", "gasp", "cheering", "applause")  # every type an event can have


@dataclass
class DetectorConfig:
    """Levels per reaction. A reaction without a level is not detected. These are for YAMNet as published; the
    fine-tuned models have their own (profiles.py)."""

    # v2 (EM-11): laughter .4 -> .25, chosen on FSD50K dev clips (docs/em-11-evaluation.md).
    # v3 (EM-11): scream .4 -> .2, the level those dev clips pointed to; a team decision.
    # Gasp keeps its v1 level: YAMNet cannot tell a gasp from heavy breathing.
    name: str = "detector-v3"
    trigger: dict[str, float] = field(
        default_factory=lambda: {"laughter": 0.25, "scream": 0.2, "gasp": 0.3}
    )
    release_ratio: float = 0.6
    refire_ms: int = 2_000
    hangover_ms: int = 1_500


@dataclass
class Frame:
    start_ms: int
    end_ms: int
    scores: dict[str, float]
    intensity: float  # 0..1 against the room baseline
    microphone: int  # microphone generation of the audio
    camera: int | None  # camera generation in effect, None while the camera is off
    aec: str
    faces: dict[str, float] | None = None  # the face model's scores, None without a face


@dataclass
class _Open:
    event: dict[str, Any]
    last_active_ms: int
    aec: str


class ReactionDetector:
    def __init__(self, config: DetectorConfig | None = None, rules: Mapping[str, TabRules] | None = None,
                 *, event_prefix: str = "evt") -> None:
        """``rules``: the reactions whose sound a face may support. Their levels replace the config's."""
        self.config = config or DetectorConfig()
        self.rules = dict(rules or {})
        self.fusions = {reaction: RollingFusion(r) for reaction, r in self.rules.items()}
        self.open: dict[str, _Open] = {}
        self._count = 0
        self._event_prefix = event_prefix

    def push(self, frame: Frame) -> list[tuple[dict[str, Any], str]]:
        """Feed one frame. Returns the events that changed, each with its AEC status."""
        cfg = self.config
        t = (frame.start_ms + frame.end_ms) // 2
        changes = []
        for reaction, level in cfg.trigger.items():
            raw = min(max(float(frame.scores.get(reaction, 0.0)), 0.0), 1.0)
            score = round(raw, 3)
            rules = self.rules.get(reaction)
            face = frame.faces.get(rules.face) if rules and frame.faces else None
            if rules:
                trigger = self.fusions[reaction].push(t, raw, face)
                hold = rules.holds(raw, face)
            else:
                trigger = score >= level
                hold = score >= level * cfg.release_ratio
            cur = self.open.get(reaction)
            if cur is None:
                if trigger:
                    changes.append(self._open(reaction, frame, t, score, face))
                continue
            ev = cur.event
            if hold:
                cur.last_active_ms = frame.end_ms
                ev["reaction"]["confidence"] = max(ev["reaction"]["confidence"], score)
                strength = max(ev["intensity"]["audio"], frame.intensity)
                visual = ev["intensity"]["visual"]
                if face is not None:
                    visual = max(visual or 0.0, face)
                ev["intensity"].update(combined=max(strength, visual or 0.0), audio=strength, visual=visual)
                if trigger and t - ev["capture"]["triggers_ms"][-1] >= cfg.refire_ms:
                    ev["capture"]["triggers_ms"].append(t)
                    ev["revision"] += 1
                    ev["phase"] = "UPDATE"
                    changes.append((copy.deepcopy(ev), cur.aec))
            elif frame.end_ms - cur.last_active_ms >= (rules.quiet_ms if rules else cfg.hangover_ms):
                changes.append(self._final(reaction))
        return changes

    def close_all(self) -> list[tuple[dict[str, Any], str]]:
        """FINAL for every open event: microphone off, stream ended, session end."""
        return [self._final(reaction) for reaction in list(self.open)]

    def reset_fusion(self) -> None:
        """Forget the observations, not the open events: the media are no longer continuous."""
        for fusion in self.fusions.values():
            fusion.reset()

    def _open(self, reaction: str, frame: Frame, t: int, score: float, face: float | None):
        self._count += 1
        ev = {
            "event_id": f"{self._event_prefix}-{self._count:04d}",
            "revision": 1,
            "phase": "OPEN",
            "reaction": {"type": reaction, "confidence": score},
            "intensity": {"combined": max(frame.intensity, face or 0.0), "audio": frame.intensity, "visual": face},
            "capture": {"triggers_ms": [t], "start_ms": frame.start_ms, "end_ms": None},
            "generations": {"microphone": frame.microphone, "camera": frame.camera},
        }
        self.open[reaction] = _Open(ev, frame.end_ms, frame.aec)
        return copy.deepcopy(ev), frame.aec

    def _final(self, reaction: str):
        if reaction in self.fusions:
            self.fusions[reaction].reset()
        cur = self.open.pop(reaction)
        ev = cur.event
        ev["revision"] += 1
        ev["phase"] = "FINAL"
        ev["capture"]["end_ms"] = cur.last_active_ms
        return copy.deepcopy(ev), cur.aec
