"""A small in-memory store of recent answers, keyed by corpus, question and corpus mark.

Card 1641: asking the same question twice must not pay for the model twice. The
mark is bumped whenever a corpus is ingested again, so an answer from before new
documents arrived can never be served afterwards. Entries expire after one hour
and only the newest 200 are kept. No third-party package is used.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Hashable, Optional, Tuple

MAX_ENTRIES = 200
TTL_SECONDS = 3600.0

# The generator's honest refusal, in the wordings the prompt and the confidence
# check already use. Such an answer is not worth keeping: the next ask should
# really try again.
UNKNOWN_ANSWER_MARKERS = (
    "i don't have information",
    "i do not have information",
    "i don't know",
    "i do not know",
    "i dont know",
    "not have enough information",
    "documents do not contain",
    "context does not contain",
)


def normalize_question(question: str) -> str:
    """Lowercase and collapse whitespace so 'What  IS mcp?' and 'what is MCP?' match."""
    return " ".join((question or "").casefold().replace("\u2019", "'").split())


def is_unknown_reply(answer: str) -> bool:
    """True for the model's honest 'I do not know' style refusals."""
    text = normalize_question(answer)
    return any(marker in text for marker in UNKNOWN_ANSWER_MARKERS)


def as_cached(result: Any) -> Any:
    """Return a copy of result with its cached flag set, for the types this app returns."""
    if hasattr(result, "model_copy"):
        return result.model_copy(update={"cached": True})
    if isinstance(result, dict):
        return {**result, "cached": True}
    try:
        return dataclasses.replace(result, cached=True)
    except (TypeError, ValueError):
        return result


class AnswerCache:
    """Newest-first bounded store with a per-entry time to live."""

    def __init__(
        self,
        max_entries: int = MAX_ENTRIES,
        ttl_seconds: float = TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: "OrderedDict[Tuple[Hashable, str, Hashable], Tuple[Any, float]]" = OrderedDict()

    @staticmethod
    def key(corpus: Hashable, question: str, mark: Hashable) -> Tuple[Hashable, str, Hashable]:
        return (corpus, normalize_question(question), mark)

    def get(self, corpus: Hashable, question: str, mark: Hashable) -> Optional[Any]:
        with self._lock:
            key = self.key(corpus, question, mark)
            entry = self._entries.get(key)
            if entry is None:
                return None
            value, stored_at = entry
            if self._clock() - stored_at >= self.ttl_seconds:
                del self._entries[key]
                return None
            return value

    def put(self, corpus: Hashable, question: str, mark: Hashable, value: Any) -> None:
        with self._lock:
            key = self.key(corpus, question, mark)
            self._entries[key] = (value, self._clock())
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def cached_call(cache: AnswerCache, corpus: Hashable, question: str, mark: Hashable,
                produce: Callable[[], Any], keep: Callable[[Any], bool]) -> Tuple[Any, bool]:
    """Return (result, cached). produce runs only on a miss; keep decides what is stored.

    A producer that raises stores nothing, so an error is asked again next time.
    """
    hit = cache.get(corpus, question, mark)
    if hit is not None:
        return hit, True
    result = produce()
    if keep(result):
        cache.put(corpus, question, mark, result)
    return result, False


ANSWER_CACHE = AnswerCache()
