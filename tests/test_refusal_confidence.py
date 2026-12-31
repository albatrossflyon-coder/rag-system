"""An answer that says "I do not know" is never rated as sure (card 5797).

confidence.py is loaded from its file, as in test_short_route_confidence.py: the package needs the vector store.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("_refusal_confidence", ROOT / "src" / "verification" / "confidence.py")
confidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(confidence)
assess_confidence = confidence.assess_confidence

TWO_GOOD_SOURCES = [{"source": "a.md", "rerank_score": 0.9}, {"source": "b.md", "rerank_score": 0.8}]
EXACT = "I don't have information on this in the provided context."


def rate(answer, citations=(), context=TWO_GOOD_SOURCES):
    return assess_confidence(answer, context, {"flagged": [], "citations": list(citations)})


@pytest.mark.parametrize("answer", [
    EXACT,
    EXACT.replace("'", "\u2019"),
    EXACT.rstrip("."),
    EXACT.upper(),
    EXACT.replace(" ", "  "),
    "I do not know. The documents do not contain that.",
    "  I don\u2019t know!  Please ask somebody else.",
    "The provided documents do not contain a price [1].",
])
def test_a_refusal_is_insufficient_evidence(answer):
    assert rate(answer) == "insufficient_evidence"


def test_a_marker_without_a_claim_does_not_make_a_refusal_sure():
    assert rate("I do not know [1].", [{"supported": True, "claim": ""}]) == "insufficient_evidence"


@pytest.mark.parametrize("answer", [
    "The MCP server is written in Rust [1]. I do not know of a second language [1].",
    "I do not know of a second language, the MCP server is written in Rust [1].",
])
def test_a_real_answer_that_mentions_the_words_keeps_its_rating(answer):
    assert rate(answer, [{"supported": True, "claim": "The MCP server is written in Rust"}]) == "high_confidence"


def test_the_exact_sentence_counts_anywhere_as_before():
    assert rate("Hello. " + EXACT, [{"supported": True, "claim": "Hello"}]) == "insufficient_evidence"


def test_other_answers_keep_their_rating():
    assert rate("The server is written in Rust.") == "medium_confidence"
    assert rate("The server is written in Rust.", context=[]) == "insufficient_evidence"
