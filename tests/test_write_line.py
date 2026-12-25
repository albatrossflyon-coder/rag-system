"""Card 2436: write_line() appends, rotates, and never damages the log on bad input."""
import json

import pytest

from src import ask_log


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "data" / "ask_log.jsonl"
    monkeypatch.setattr(ask_log, "LOG_FILE", path)
    return path


def entry(**changes):
    """The shape logged() sends to write_line()."""
    value = {
        "time": "2026-12-25T17:49:58+00:00",
        "corpus": "demo",
        "sources": ["mcp-protocol.md"],
        "confidence": "high_confidence",
        "seconds": 0.12,
        "error": None,
    }
    value.update(changes)
    return value


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_write_line_appends_real_entries(log):
    first = entry()
    second = entry(corpus="personal", sources=[], confidence=None, error="TimeoutError")

    ask_log.write_line(first)
    ask_log.write_line(second)

    assert lines(log) == [first, second]


def test_write_line_keeps_empty_and_partial_entries(log):
    ask_log.write_line({})
    ask_log.write_line({"corpus": "demo"})

    assert lines(log) == [{}, {"corpus": "demo"}]


def test_write_line_rotates_when_the_log_reaches_the_limit(log, monkeypatch):
    old = entry()
    ask_log.write_line(old)
    monkeypatch.setattr(ask_log, "MAX_BYTES", log.stat().st_size)
    new = entry(corpus="personal")

    ask_log.write_line(new)

    assert lines(log) == [new]
    assert lines(log.with_name(log.name + ".1")) == [old]


def test_write_line_leaves_the_log_alone_for_a_broken_entry(log, monkeypatch):
    old = entry()
    ask_log.write_line(old)
    monkeypatch.setattr(ask_log, "MAX_BYTES", 1)

    ask_log.write_line(entry(confidence=object()))

    assert lines(log) == [old]
    assert not log.with_name(log.name + ".1").exists()


def test_write_line_swallows_a_write_error(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    monkeypatch.setattr(ask_log, "LOG_FILE", blocker / "ask_log.jsonl")

    ask_log.write_line(entry())
