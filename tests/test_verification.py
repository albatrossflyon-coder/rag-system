import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.verification import assess_confidence, build_clarifying_question, decide_action, parse_conflicts, verify_citations


class CitationCheckerTests(unittest.TestCase):
    def test_supported_claim_passes(self):
        answer = "MCP is a protocol for connecting AI models to tools. [Source: mcp-protocol.md]"
        context = [{"source": "mcp-protocol.md", "content": "The Model Context Protocol (MCP) lets AI models call external tools and data sources."}]
        result = verify_citations(answer, context)
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["supported"], 1)
        self.assertEqual(result["flagged"], [])

    def test_hallucinated_source_is_flagged(self):
        answer = "The sky is green on Tuesdays. [Source: nonexistent-file.md]"
        context = [{"source": "mcp-protocol.md", "content": "The Model Context Protocol (MCP) lets AI models call external tools."}]
        result = verify_citations(answer, context)
        self.assertEqual(result["checked"], 1)
        self.assertEqual(result["supported"], 0)
        self.assertFalse(result["citations"][0]["exists"])

    def test_unsupported_claim_is_flagged(self):
        answer = "Bananas are the best programming language ever invented. [Source: mcp-protocol.md]"
        context = [{"source": "mcp-protocol.md", "content": "The Model Context Protocol (MCP) lets AI models call external tools and data sources."}]
        result = verify_citations(answer, context)
        self.assertEqual(result["checked"], 1)
        self.assertFalse(result["citations"][0]["supported"])

    def test_old_source_is_flagged_stale(self):
        answer = "MCP lets models call external tools. [Source: mcp-protocol.md]"
        old_timestamp = time.time() - (120 * 86400)  # 120 days old, past the 90-day threshold
        context = [{
            "source": "mcp-protocol.md",
            "content": "The Model Context Protocol (MCP) lets AI models call external tools and data sources.",
            "metadata": {"modified_at": old_timestamp},
        }]
        result = verify_citations(answer, context)
        self.assertTrue(result["citations"][0]["stale"])

    def test_recent_source_is_not_stale(self):
        answer = "MCP lets models call external tools. [Source: mcp-protocol.md]"
        recent_timestamp = time.time() - (5 * 86400)  # 5 days old
        context = [{
            "source": "mcp-protocol.md",
            "content": "The Model Context Protocol (MCP) lets AI models call external tools and data sources.",
            "metadata": {"modified_at": recent_timestamp},
        }]
        result = verify_citations(answer, context)
        self.assertFalse(result["citations"][0]["stale"])

    def test_missing_modified_at_is_not_stale(self):
        answer = "MCP lets models call external tools. [Source: mcp-protocol.md]"
        context = [{"source": "mcp-protocol.md", "content": "The Model Context Protocol (MCP) lets AI models call external tools and data sources."}]
        result = verify_citations(answer, context)
        self.assertFalse(result["citations"][0]["stale"])

    def test_missing_source_does_not_shift_later_claim_embeddings(self):
        answer = "Cats meow. [Source: fake.md] Python is dynamically typed. [Source: python.md]"
        context = [{
            "source": "python.md",
            "content": "Python is dynamically typed.",
            "embedding": [0.0, 1.0],
        }]
        vectors = {
            "Cats meow.": [1.0, 0.0],
            "Python is dynamically typed.": [0.0, 1.0],
        }
        with patch("src.verification.citation_checker.get_shared_embedding_model", return_value=object()), \
                patch("src.verification.citation_checker.embed_texts",
                      side_effect=lambda model, texts: [vectors[text] for text in texts]):
            result = verify_citations(answer, context)

        self.assertFalse(result["citations"][0]["exists"])
        self.assertEqual(result["citations"][1]["similarity"], 1.0)
        self.assertTrue(result["citations"][1]["supported"])


class ConflictDetectionTests(unittest.TestCase):
    def test_no_conflict_markers_returns_empty(self):
        answer = "MCP lets models call external tools. [Source: mcp-protocol.md]"
        self.assertEqual(parse_conflicts(answer), [])

    def test_single_conflict_marker_is_extracted(self):
        answer = (
            "Contoso Robotics' remote policy changed. [Conflict: one posting says fully remote, "
            "a newer posting says hybrid 3 days/week] The newer posting is more current."
        )
        conflicts = parse_conflicts(answer)
        self.assertEqual(len(conflicts), 1)
        self.assertIn("fully remote", conflicts[0])
        self.assertIn("hybrid", conflicts[0])

    def test_multiple_conflict_markers_are_all_extracted(self):
        answer = "[Conflict: salary differs] and also [Conflict: location differs]"
        self.assertEqual(len(parse_conflicts(answer)), 2)


class ConfidenceTests(unittest.TestCase):
    def test_empty_context_is_insufficient(self):
        confidence = assess_confidence("anything", [], {"flagged": []})
        self.assertEqual(confidence, "insufficient_evidence")

    def test_refusal_phrase_is_insufficient(self):
        confidence = assess_confidence(
            "I don't have information on this in the provided context.",
            [{"source": "x.md", "rerank_score": 0.9}],
            {"flagged": []},
        )
        self.assertEqual(confidence, "insufficient_evidence")

    def test_flagged_citation_caps_at_medium(self):
        confidence = assess_confidence(
            "some answer",
            [{"source": "a.md", "rerank_score": 0.9}, {"source": "b.md", "rerank_score": 0.9}],
            {"flagged": [{"claim": "x"}]},
        )
        self.assertEqual(confidence, "medium_confidence")

    def test_detected_conflict_returns_conflicting_evidence(self):
        confidence = assess_confidence(
            "answer with a conflict",
            [{"source": "a.md", "rerank_score": 0.9}],
            {"flagged": [], "citations": [{"stale": False}]},
            conflicts=["remote policy changed"],
        )
        self.assertEqual(confidence, "conflicting_evidence")

    def test_all_stale_citations_return_stale_evidence(self):
        confidence = assess_confidence(
            "some answer",
            [{"source": "a.md", "rerank_score": 0.9}],
            {"flagged": [], "citations": [{"stale": True}, {"stale": True}]},
        )
        self.assertEqual(confidence, "stale_evidence")

    def test_mixed_staleness_does_not_trigger_stale_evidence(self):
        confidence = assess_confidence(
            "some answer",
            [{"source": "a.md", "rerank_score": 0.9}, {"source": "b.md", "rerank_score": 0.9}],
            {"flagged": [], "citations": [{"stale": True}, {"stale": False}]},
        )
        self.assertNotEqual(confidence, "stale_evidence")

    def test_conflict_takes_priority_over_staleness(self):
        confidence = assess_confidence(
            "some answer",
            [{"source": "a.md", "rerank_score": 0.9}],
            {"flagged": [], "citations": [{"stale": True}]},
            conflicts=["remote policy changed"],
        )
        self.assertEqual(confidence, "conflicting_evidence")


class ActionDecisionTests(unittest.TestCase):
    def test_insufficient_after_retry_means_clarify(self):
        self.assertEqual(decide_action("insufficient_evidence", retried=True), "clarify")

    def test_insufficient_without_retry_yet_means_answer(self):
        # The retry itself already happened by the time decide_action is called in the real
        # flow -- this just confirms the function doesn't clarify prematurely if retried=False.
        self.assertEqual(decide_action("insufficient_evidence", retried=False), "answer")

    def test_high_confidence_means_answer(self):
        self.assertEqual(decide_action("high_confidence", retried=False), "answer")

    def test_conflicting_evidence_means_answer_not_clarify(self):
        # A detected conflict is still a real, gradeable answer (flagged) -- not the same as
        # having nothing to say.
        self.assertEqual(decide_action("conflicting_evidence", retried=True), "answer")


class ClarifyingQuestionTests(unittest.TestCase):
    def test_names_real_sources_from_context(self):
        context = [{"source": "mcp-protocol.md"}, {"source": "career-ops.md"}]
        question = build_clarifying_question(context)
        self.assertIn("mcp-protocol.md", question)
        self.assertIn("career-ops.md", question)

    def test_trailing_text_after_last_citation_is_captured(self):
        """Text after the final [Source: ...] marker is kept on the last claim."""
        answer = "Buy apples [Source: fruits.md] for healthy eating"
        context = [
            {"source": "fruits.md", "content": "Apples are nutritious."}
        ]
        result = verify_citations(answer, context)
        self.assertEqual(result["checked"], 1)
        citation = result["citations"][0]
        self.assertIn("healthy eating", citation["claim"])
        self.assertTrue(citation["supported"])

    def test_empty_context_gives_generic_prompt(self):
        question = build_clarifying_question([])
        self.assertIn("rephrase", question.lower())


if __name__ == "__main__":
    unittest.main()
