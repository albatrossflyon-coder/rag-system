"""Card 1572: one line per question, private by default, and never in the way of an answer."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import ask_log


@pytest.fixture
def log(tmp_path, monkeypatch):
    monkeypatch.setattr(ask_log, "LOG_FILE", tmp_path / "ask_log.jsonl")
    return ask_log.LOG_FILE


def good():
    return SimpleNamespace(sources=["mcp-protocol.md"], confidence="high_confidence")


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_one_line_without_the_words_of_the_question(log):
    assert ask_log.logged("demo", "my private question", good).confidence == "high_confidence"
    [entry] = lines(log)
    assert entry["corpus"] == "demo" and entry["sources"] == ["mcp-protocol.md"] and entry["error"] is None
    assert set(entry) == {"time", "corpus", "sources", "confidence", "seconds", "error"}
    assert "private" not in log.read_text(encoding="utf-8")


def test_words_only_when_switched_on(log):
    ask_log.logged("demo", "what is MCP?", good, keep_words=True)
    assert lines(log)[0]["question"] == "what is MCP?"


def test_an_error_is_logged_and_still_raised(log):
    def broken():
        raise TimeoutError("model did not answer")
    with pytest.raises(TimeoutError):
        ask_log.logged("personal", "x", broken)
    assert lines(log)[0]["error"] == "TimeoutError"


def test_a_log_that_can_not_be_written_never_breaks_the_answer(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    monkeypatch.setattr(ask_log, "LOG_FILE", blocker / "ask_log.jsonl")
    assert ask_log.logged("demo", "x", good).sources


def test_only_one_old_file_is_kept(log, monkeypatch):
    monkeypatch.setattr(ask_log, "MAX_BYTES", 1)
    for _ in range(4):
        ask_log.logged("demo", "x", good)
    assert sorted(p.name for p in log.parent.iterdir()) == ["ask_log.jsonl", "ask_log.jsonl.1"]
    assert len(lines(log)) == 1


def test_every_web_question_goes_through_the_log():
    api = (Path(__file__).parents[1] / "api" / "main.py").read_text(encoding="utf-8")
    assert "return logged(" in api and api.count("_answer(") == 2
