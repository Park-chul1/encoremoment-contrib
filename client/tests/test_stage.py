"""The main screen's helpers (ui/stage.py): REC clock, summary and highlight wording."""
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")

from encore_client.ui.stage import clock, duration_text, level, most_frequent, reaction_name  # noqa: E402


def test_clock_and_duration():
    assert clock(0) == "00:00:00"
    assert clock(754.9) == "00:12:34"
    assert clock(-3) == "00:00:00"
    assert duration_text(42) == "42 s"
    assert duration_text(125) == "2 min"
    assert duration_text(6120) == "1 h 42 min"


def test_reaction_words():
    assert reaction_name("laughter") == "Laughter"
    assert reaction_name("") == "Reaction"
    assert (level(None), level(0.2), level(0.5), level(0.9)) == ("", "low", "medium", "high")


def test_most_frequent():
    items = [SimpleNamespace(type=t) for t in ("laughter", "gasp", "laughter")]
    assert most_frequent(items) == "Laughter ×2"
    assert most_frequent([]) == "—"
