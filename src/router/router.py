"""RAG Router: a small rule-based router that classifies a question and picks
which search steps it actually needs.

Four question kinds:
  one_fact           -- a single lookup ("What is MCP?")
  compare_two_things -- two things set against each other ("Compare A and B")
  whole_corpus       -- a sweep over everything ("List all documents")
  chat               -- a greeting / small talk, no corpus search at all

Search steps are "retrieve" (hybrid BM25 + dense search) and "rerank"
(cross-encoder reordering). Answer generation happens for every non-chat
question; the router only decides how much searching is worth doing first.

The order matters: chat is checked first so "what's up" stays a greeting
instead of being read as a one-fact lookup.
"""

from __future__ import annotations

import re
from typing import Dict, List

# The search steps a question can run. "rerank" only makes sense after "retrieve".
SEARCH_STEPS = ["retrieve", "rerank"]

QUESTION_KINDS: Dict[str, Dict[str, object]] = {
    "chat": {
        "pattern": re.compile(
            r"^\s*(hi|hello|hey|yo)( there| again| all)?\s*[!?.]*\s*$"
            r"|^\s*(how are you|how's it going|what's up|whats up|chat|thanks|thank you)\s*[!?.]*\s*$",
            re.IGNORECASE,
        ),
        "steps": [],
    },
    "compare_two_things": {
        "pattern": re.compile(
            r"\b(compare|comparison|difference between|differ|versus|vs\.?|better than|which is better)\b",
            re.IGNORECASE,
        ),
        # Comparing needs the wider candidate pool reordered before the answer is written.
        "steps": ["retrieve", "rerank"],
    },
    "whole_corpus": {
        "pattern": re.compile(
            r"^\s*(list|show me all|show all|everything|across the whole|across all|all of|show me everything)\b"
            r"|\b(every document|whole corpus|entire corpus|all documents)\b",
            re.IGNORECASE,
        ),
        # A corpus sweep wants breadth, not a top-k rerank that would cut it down.
        "steps": ["retrieve"],
    },
    "one_fact": {
        "pattern": re.compile(
            r"^\s*(what|who|where|when|which|how many|how much|does|do|is|are)\b",
            re.IGNORECASE,
        ),
        # One fact is one lookup: the hybrid top hit is already the answer's source.
        "steps": ["retrieve"],
    },
}


def classify_question(query: str) -> str:
    """Return the question kind for query, or 'general' when no rule matches."""
    query_stripped = query.strip()
    if not query_stripped:
        return "general"
    for kind, info in QUESTION_KINDS.items():
        if info["pattern"].search(query_stripped):
            return kind
    return "general"


def get_steps_for_kind(kind: str, router_enabled: bool = False) -> List[str]:
    """Which search steps to run for a kind.

    Router off is the old behavior: every question runs every search step.
    """
    if not router_enabled:
        return list(SEARCH_STEPS)
    if kind in QUESTION_KINDS:
        return list(QUESTION_KINDS[kind]["steps"])
    return list(SEARCH_STEPS)


def should_skip_step(step: str, kind: str, router_enabled: bool = False) -> bool:
    """True only when the router is on and this kind does not need step."""
    if not router_enabled:
        return False
    return step not in get_steps_for_kind(kind, router_enabled=True)


def route_query(query: str, router_enabled: bool = False) -> Dict[str, object]:
    """Classify query and return the routing choice.

    The returned dict is what goes into the answer details:
      question_kind -- one of the four kinds (or 'general')
      steps_to_run  -- ordered search steps the pipeline should execute
      steps_to_skip -- ordered search steps it can skip
    """
    kind = classify_question(query)
    steps_to_run = get_steps_for_kind(kind, router_enabled=router_enabled)
    steps_to_skip = [
        step for step in SEARCH_STEPS
        if should_skip_step(step, kind, router_enabled=router_enabled)
    ]
    return {
        "question_kind": kind,
        "steps_to_run": steps_to_run,
        "steps_to_skip": steps_to_skip,
    }
