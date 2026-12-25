"""One JSON line per question asked (card 1572), so weak answers can be found later.

Holds the time, which corpus, the sources used, the confidence, the seconds and the
kind of error. Never the caller's address, and the question's own words only when
LOG_QUESTION_TEXT is on. A log that can not be written never breaks an answer.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parents[1] / "data" / "ask_log.jsonl"
MAX_BYTES = 1_000_000  # then it becomes ask_log.jsonl.1, and only that one old file is kept


def write_line(entry: dict) -> None:
    try:
        serialized = json.dumps(entry, ensure_ascii=False) + "\n"
    except (TypeError, ValueError):
        pass
    else:
        try:
            LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            if LOG_FILE.exists() and LOG_FILE.stat().st_size >= MAX_BYTES:
                os.replace(LOG_FILE, LOG_FILE.with_name(LOG_FILE.name + ".1"))
            with LOG_FILE.open("a", encoding="utf-8") as handle:
                handle.write(serialized)
        except OSError:
            pass


def logged(corpus: str, question: str, answer, keep_words: bool = False):
    """Run answer() and write one line about it. What it returns or raises is passed on unchanged."""
    start = time.monotonic()
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "corpus": corpus,
             "sources": [], "confidence": None, "seconds": 0.0, "error": None}
    if keep_words:
        entry["question"] = question
    try:
        result = answer()
        entry["sources"] = list(getattr(result, "sources", None) or [])
        entry["confidence"] = getattr(result, "confidence", None)
        return result
    except Exception as exc:
        entry["error"] = type(exc).__name__
        raise
    finally:
        entry["seconds"] = round(time.monotonic() - start, 2)
        write_line(entry)
