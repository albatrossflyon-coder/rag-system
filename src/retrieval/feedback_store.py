"""Persisted retrieval feedback: remember which source(s) actually answered a query that the
first retrieval pass missed, so a similar future query gets boosted toward them directly.

ChatGPT's original "learning from failed searches" idea assumes a human follow-up signal (the
user keeps asking until the right doc turns up). This system has no UI for that, but the
sufficiency-retry mechanism already computes the honest equivalent: a query that came back
insufficient_evidence on the first pass, then resolved on the widened retry, IS a real
"first attempt missed, wider one found it" signal -- this module just remembers it.

ponytail: a flat JSON list with a linear cosine-similarity scan, not a vector index. Fine at the
scale a single person's session-driven feedback log actually reaches; add real indexing (or
prune old entries) before this matters at scale.
"""

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from .vector_store import cosine_similarity, embed_texts, get_shared_embedding_model

SIMILARITY_THRESHOLD = 0.85


class FeedbackStore:
    """Load/append a small JSON log of (query, resolved sources) pairs from real retry outcomes."""

    def __init__(self, path: Path):
        self._path = path
        self._lock = threading.Lock()  # questions are answered side by side
        self._entries: List[Dict[str, Any]] = []
        if path.exists():
            try:
                self._entries = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                # Unreadable file: keep it beside the new one, the next save would write over it.
                path.replace(path.with_name(path.name + ".broken"))

    def record_resolution(self, query: str, resolved_sources: List[str]) -> None:
        """Log that `query` was only answerable after a widened retry, and these are the real
        sources the wider pass found."""
        if not resolved_sources:
            return
        model = get_shared_embedding_model()
        embedding = embed_texts(model, [query])[0]
        with self._lock:
            self._entries.append({
                "query": query,
                "query_embedding": embedding,
                "resolved_sources": resolved_sources,
                "logged_at": time.time(),
            })
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._entries), encoding="utf-8")

    def find_boost_sources(self, query: str) -> Set[str]:
        """Sources previously resolved by a similar failed-then-retried query."""
        if not self._entries:
            return set()
        model = get_shared_embedding_model()
        query_embedding = embed_texts(model, [query])[0]
        boosted: Set[str] = set()
        for entry in self._entries:
            if cosine_similarity(query_embedding, entry["query_embedding"]) >= SIMILARITY_THRESHOLD:
                boosted.update(entry["resolved_sources"])
        return boosted
